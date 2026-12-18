"""Frozen language backbone for the pinned Qwen3.5-27B symmetric GPTQ snapshot."""
import json
from collections import defaultdict

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel


class FrozenProduct(torch.autograd.Function):
    """Keep packed weights between passes. Reconstruct one matrix per operation."""

    @staticmethod
    def forward(ctx, x, layer):
        ctx.layer = layer
        return x @ layer.unpack(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad @ ctx.layer.unpack(grad.dtype).T, None


class PackedMLPLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        n, m = linear.in_features, linear.out_features
        for name, shape in dict(qweight=(n // 8, m), qzeros=(n // 128, m // 8),
                                g_idx=(n,), scales=(n // 128, m)).items():
            self.register_buffer(name, torch.empty(shape, device="meta"))

    def validate(self):
        # Symmetric GPTQ v1 stores zero_point - 1. Some exporters store 8 directly.
        if self.qweight.dtype != torch.int32 or self.qzeros.dtype != torch.int32:
            raise ValueError("Expected int32 packed weights and zeros")
        if not ((self.qzeros == 0x77777777).all() | (self.qzeros == 0x88888888 - 2**32).all()):
            raise ValueError("Unexpected GPTQ zero points, refusing to guess")
        if not torch.equal(self.g_idx, torch.arange(self.g_idx.numel(), device=self.g_idx.device) // 128):
            raise ValueError("Unexpected GPTQ group permutation")
        if not torch.isfinite(self.scales).all():
            raise ValueError("Invalid GPTQ scale")

    def unpack(self, dtype):
        # Each int32 packs eight successive input channels, low nibble first.
        shifts = torch.arange(0, 32, 4, device=self.qweight.device, dtype=torch.int32)
        values = (self.qweight[:, None, :] >> shifts[None, :, None]).bitwise_and_(15)
        values = values.reshape(len(self.scales), 128, -1).to(dtype)
        return values.sub_(8).mul_(self.scales[:, None, :]).flatten(0, 1)

    def forward(self, x):
        return FrozenProduct.apply(x, self)


def check_product(device):
    """Compare packed forward and input gradients to a small dense reference."""
    codes = torch.arange(256 * 16, device=device).reshape(256, 16)
    codes = (codes // 16 + codes % 16) % 16
    layer = PackedMLPLinear(nn.Linear(256, 16, bias=False))
    layer.g_idx = torch.arange(256, device=device, dtype=torch.int32) // 128
    layer.qzeros = torch.full((2, 2), 0x77777777, device=device, dtype=torch.int32)
    layer.scales = torch.tensor([0.125, 0.25], device=device)[:, None].expand(2, 16)
    layer.qweight = sum(codes[i::8] << (4 * i) for i in range(8)).int()
    layer.validate()
    reference = (codes - 8) * layer.scales.repeat_interleave(128, dim=0)
    x = torch.ones(2, 256, device=device, requires_grad=True)
    actual = layer(x)
    torch.testing.assert_close(actual, x @ reference)
    actual.sum().backward()
    torch.testing.assert_close(x.grad, reference.sum(1).expand_as(x))


def load_backbone(folder, device):
    config = json.loads((folder / "config.json").read_text())
    q = config["quantization_config"]
    if (q["quant_method"], q["bits"], q["group_size"], q["sym"], q["desc_act"]) != (
            "gptq", 4, 128, True, False):
        raise ValueError("Expected symmetric GPTQ-4 group 128 without activation ordering")
    cfg = Qwen3_5TextConfig.from_dict(config["text_config"])
    cfg.use_cache = False
    with init_empty_weights(include_buffers=False):
        net = Qwen3_5TextModel(cfg)
    for layer in net.layers:
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(layer.mlp, name, PackedMLPLinear(getattr(layer.mlp, name)))

    load_component(net, folder, device, "model.language_model.")
    for module in net.modules():
        if isinstance(module, PackedMLPLinear):
            module.validate()
    print("Loaded frozen GPTQ language model", flush=True)
    return net


def load_vision(folder, device):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
    config = json.loads((folder / "config.json").read_text())["vision_config"]
    with init_empty_weights(include_buffers=False):
        net = Qwen3_5VisionModel(Qwen3_5VisionConfig.from_dict(config))
    load_component(net, folder, device, "model.visual.")
    return net.eval()


def load_component(net, folder, device, prefix):
    index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(list)
    for key, shard in index.items():
        if key.startswith(prefix):
            shards[shard].append(key)
    weights = {}
    for shard, keys in sorted(shards.items()):
        path = (folder / shard).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Invalid shard path")
        print("Reading", shard, flush=True)
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            for key in keys:
                weights[key.removeprefix(prefix)] = tensors.get_tensor(key).to(device)
    net.load_state_dict(weights, strict=True, assign=True)
    net.to(device).requires_grad_(False)
