"""State-conditioned Gaussian policy with GPTQ or BF16/NF4 training paths."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import torch
from torch import nn
from torch.distributions import Normal
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

cfg = os.environ
root = Path(cfg.get("RUN_ROOT", ""))
int4 = cfg.get("TRAIN_BASE") == "int4"
base = Path(cfg["MODEL_ROOT"]) / ("int4" if int4 else "bf16")
smoke = sys.argv[1] == "smoke"
sft_dir = root / "sft"
sft = smoke or sys.argv[1] == "sft"
dest = sft_dir if sft else root / "ppo"
if not smoke and dest.exists():
    raise SystemExit(f"Output exists: {dest}. Choose a new run or archive this output.")

if not sft:
    if not (sft_dir / "READY").exists():
        raise SystemExit("Complete SFT first")
    if json.loads((sft_dir / "READY").read_text()).get("base", "bf16") != base.name:
        raise SystemExit("SFT base mismatch: select ppo-int4 for GPTQ or ppo for BF16 SFT")
    sim_index = 1 if int4 else 2
    ids = cfg.get("CUDA_VISIBLE_DEVICES", "0,1,2").split(",")
    if len(set(ids[:sim_index + 1])) != sim_index + 1:
        raise SystemExit(f"Allocate {sim_index + 1} distinct GPUs")
    cfg["CUDA_VISIBLE_DEVICES"] = ",".join(ids[:sim_index])

torch.manual_seed(42)
for key in ("HORIZON", "NUM_ENVS", "UPDATES", "SFT_EPOCHS"):
    if int(cfg[key]) < 1:
        raise ValueError(f"{key} must be positive")
if not sft and int(cfg["NUM_ENVS"]) * int(cfg["HORIZON"]) < 2:
    raise ValueError("PPO requires at least two transitions")
device = "cuda:0"
out = device if sft or int4 else "cuda:1"


def data():
    with open(cfg["SFT_DATA"], encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                x, a = torch.tensor(row["obs"]).float(), torch.tensor(row["action"]).float()
                if x.ndim != 1 or a.ndim != 1 or not x.numel() or not a.numel():
                    raise ValueError("Expected nonempty vectors")
                if not x.isfinite().all() or not (a.abs() <= 1).all():
                    raise ValueError("Invalid observation or action outside [-1, 1]")
                yield x[None], a[None]


def metadata(obs_size, act_size):
    meta = {"task": cfg["TASK"], "instruction": cfg["INSTRUCTION"],
            "obs": obs_size, "action": act_size}
    if int4:
        meta.update(base="int4", revision=json.loads((base / ".verified.json").read_text())["revision"])
    return meta


def build(obs_size, act_size):
    global net, actor, tokenizer
    expected = "H100" if sft else "4090"
    if not int4:
        for i in range(1 if sft else 2):
            if expected not in torch.cuda.get_device_name(i):
                raise RuntimeError(f"Expected {expected} on GPU {i}")
    options = dict(dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True)
    if not sft and not int4:
        # Explicit layer split avoids inference-only CPU/disk dispatch hooks.
        mapping = {"model.visual": 0, "model.language_model.embed_tokens": 0,
                   "model.language_model.rotary_emb": 0, "model.language_model.norm": 1,
                   "lm_head": 1}
        mapping.update({f"model.language_model.layers.{i}": i // 32 for i in range(64)})
        options.update(device_map=mapping, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16))
    tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left")
    if int4:
        from gptq_base import check_product, load_backbone
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise SystemExit("GPTQ training requires CUDA with BF16 support")
        print(torch.cuda.get_device_name(0), "free GiB", torch.cuda.mem_get_info()[0] / 2**30)
        if smoke:
            check_product(device)
        backbone = load_backbone(base, device)
    else:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(base, **options)
        model.requires_grad_(False)
        backbone = model.model.language_model
    if sft:
        net = get_peft_model(backbone, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"]))
    else:
        net = PeftModel.from_pretrained(backbone, sft_dir / "adapter", is_trainable=True)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net.train()
    actor = nn.Linear(backbone.config.hidden_size, act_size).to(out)
    if not sft:
        actor.load_state_dict(torch.load(sft_dir / "head.pt", map_location=out, weights_only=True))
    net.print_trainable_parameters()
    return metadata(obs_size, act_size)


def mean(states):
    texts = [cfg["INSTRUCTION"] + "\nState: " + " ".join(f"{v:.5g}" for v in row)
             + "\nAction:" for row in states.tolist()]
    tokens = tokenizer(texts, padding=True, return_tensors="pt", return_token_type_ids=False)
    if tokens.input_ids.shape[1] > 1024:
        raise ValueError("State prompt exceeds 1024 tokens")
    hidden = net(**tokens.to(device), use_cache=False).last_hidden_state
    return actor(hidden[:, -1].to(out).float())


def params():
    return [p for p in net.parameters() if p.requires_grad] + list(actor.parameters())


def update(loss, opt, variables):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(variables, 1.0, error_if_nonfinite=True)
    opt.step()


def save(meta, extra=None):
    dest.mkdir(parents=True, exist_ok=False)
    net.save_pretrained(dest / "adapter", save_embedding_layers=False)
    torch.save(actor.state_dict(), dest / "head.pt")
    if extra:
        torch.save(extra, dest / "ppo.pt")
    (dest / "READY").write_text(json.dumps(meta))


def supervise():
    if smoke and not cfg.get("SFT_DATA"):
        x, a = torch.tensor([[0.01, 0., -0.02, 0.04]]), torch.tensor([[0.1]])
    else:
        sample = next(data(), None)
        if sample is None:
            raise SystemExit("SFT_DATA contains no samples")
        x, a = sample
    meta = build(x.shape[-1], a.shape[-1])
    variables = params()
    opt = torch.optim.AdamW(variables, lr=2e-5, weight_decay=0.0 if int4 else 0.01)
    if smoke:
        adapters = [p for n, p in net.named_parameters() if "lora_B" in n and p.requires_grad]
        if not adapters:
            raise RuntimeError("No LoRA parameters found")
        before = [p.detach().clone() for p in adapters]
        head = actor.weight.detach().clone()
        loss = (mean(x).tanh() - a.to(out)).square().mean()
        update(loss, opt, variables)
        if not torch.isfinite(loss) or torch.equal(head, actor.weight) or not any(
                not torch.equal(old, p) for old, p in zip(before, adapters)):
            raise RuntimeError("Expected finite loss and updated LoRA and action head")
        print("PASS: GPTQ LoRA + head update", loss.item(),
              "peak GiB", torch.cuda.max_memory_allocated() / 2**30)
        return
    for epoch in range(int(cfg["SFT_EPOCHS"])):
        for step, (x, a) in enumerate(data()):
            if x.shape[-1] != meta["obs"] or a.shape[-1] != meta["action"]:
                raise ValueError("Inconsistent data dimensions")
            loss = (mean(x).tanh() - a.to(out)).square().mean()
            update(loss, opt, variables)
            if step % 10 == 0:
                print(epoch, step, "SFT MSE", loss.item(), flush=True)
    save(meta)


def ppo(sock):
    stream = sock.makefile("rb")

    def read():
        line = stream.readline()
        if not line:
            raise RuntimeError("Isaac Lab worker disconnected, check its log")
        return json.loads(line)

    states, dim = read()
    x = torch.tensor(states, dtype=torch.float32)
    expected = json.loads((sft_dir / "READY").read_text())
    if expected != metadata(x.shape[1], dim):
        raise ValueError("SFT and Isaac Lab task, instruction or dimensions differ")
    meta = build(x.shape[-1], dim)
    critic = nn.Sequential(nn.Linear(x.shape[-1], 128), nn.Tanh(), nn.Linear(128, 1)).to(out)
    log_std = nn.Parameter(torch.full((dim,), -1.0, device=out))
    variables = params() + [log_std] + list(critic.parameters())
    opt = torch.optim.AdamW([{"params": params(), "lr": 1e-6},
                             {"params": [log_std, *critic.parameters()], "lr": 3e-4}])

    def distribution(state):
        return Normal(mean(state), log_std.clamp(-5, 1).exp())

    def value(state):
        return critic(state.to(out)).squeeze(-1)

    for iteration in range(int(cfg["UPDATES"])):
        batch = []
        with torch.no_grad():
            for _ in range(int(cfg["HORIZON"])):
                dist = distribution(x)
                z = dist.sample()
                sock.sendall((json.dumps(z.tanh().tolist(), allow_nan=False) + "\n").encode())
                obs, rewards, done = read()
                batch.append((x, z, dist.log_prob(z).sum(-1), value(x),
                              torch.tensor(rewards, device=out).flatten(),
                              1 - torch.tensor(done, device=out).float().flatten()))
                x = torch.tensor(obs, dtype=torch.float32)
            next_v, gae = value(x), 0
            advantages = []
            for _, _, _, v, reward, live in reversed(batch):
                gae = reward + .99 * live * next_v - v + .99 * .95 * live * gae
                advantages.append(gae)
                next_v = v
            adv = torch.stack(advantages[::-1])
            targets = adv + torch.stack([b[3] for b in batch])
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        for _ in range(2):
            for i in torch.randperm(len(batch)).tolist():
                state, z, old, *_ = batch[i]
                # The fixed tanh Jacobian cancels in the likelihood ratio.
                ratio = (distribution(state).log_prob(z).sum(-1) - old).exp()
                surrogate = torch.minimum(ratio * adv[i], ratio.clamp(.8, 1.2) * adv[i])
                loss = -surrogate.mean() + .5 * (value(state) - targets[i]).square().mean()
                update(loss, opt, variables)
        print("PPO", iteration, "mean reward", torch.stack([b[4] for b in batch]).mean().item(),
              "last loss", loss.item(), flush=True)
    save(meta, {"critic": critic.state_dict(), "log_std": log_std.detach()})


if sft:
    supervise()
else:
    parent, child = socket.socketpair()
    worker_env = dict(cfg, CUDA_VISIBLE_DEVICES=ids[sim_index])
    worker = subprocess.Popen([cfg["ISAAC_PYTHON"], "sim.py", str(child.fileno())],
                              pass_fds=(child.fileno(),), env=worker_env)
    child.close()
    try:
        parent.settimeout(900)
        ppo(parent)
    finally:
        parent.shutdown(socket.SHUT_RDWR)
        parent.close()
        try:
            worker.wait(timeout=30)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()
