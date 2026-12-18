"""Temporal SFT on RGB clips with interval supervision. Read-only archive."""
import collections
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

SIDE = 256
FRAMES = 16
ROOT = Path(os.environ["TEMPORAL_ROOT"]).resolve()


def dataset():
    labels = list(ROOT.glob("Experiments/*/qwen_time_*/labels.json"))
    if len(labels) != 1:
        raise ValueError(f"Expected one temporal labels.json, found {len(labels)}")
    records = json.loads(labels[0].read_text(encoding="utf-8"))
    rows = [r for r in records if r["part"] == "train" and r["ds"] in ("T", "A")]
    held = {(r["ds"], r["seq"]) for r in records if r["part"] != "train"}
    if not rows or any((r["ds"], r["seq"]) in held for r in rows):
        raise ValueError("Empty train split or sequence leakage")
    counts = collections.Counter()
    for r in rows:
        path = (ROOT / r["video"]).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise FileNotFoundError(path)
        if r["n"] < 1 or r["step"] < 1:
            raise ValueError(f"Invalid length/stride: {r['k']}")
        for start, stop, left, right in r["intervals"]:
            if not (math.isfinite(start) and math.isfinite(stop) and start < stop):
                raise ValueError(f"Invalid interval: {r['k']}")
        counts[r["ds"]] += 1
    print("Training clips", dict(counts), "unique sequences",
          len({(r["ds"], r["seq"]) for r in rows}), "held out", len(held))
    return rows


def targets(row, ticks):
    # Endpoints are exclusive. A truncated boundary contributes no peak.
    y = np.zeros((len(ticks), 3), dtype=np.float32)
    for a, b, left, right in row["intervals"]:
        y[(ticks >= a) & (ticks < b), 0] = 1
        for j, frame, truncated in ((1, a, left), (2, b, right)):
            if not truncated:
                y[:, j] = np.maximum(y[:, j], np.exp(-0.5 * ((ticks - frame) / 4.)**2))
    return y


def clip(row, rng):
    step, n = row["step"], row["n"]
    end = max(0, n - 1 - step * (FRAMES - 1))
    first = rng.randint(0, end)
    if row["intervals"] and rng.random() < 0.7:
        interval = rng.choice(row["intervals"])
        first = min(end, max(0, int(rng.choice(interval[:2])) - rng.randrange(FRAMES) * step))
    ticks = np.arange(first, min(n, first + step * FRAMES), step)
    filt = (f"trim=start_frame={first}:end_frame={ticks[-1]+1},"
            f"select=not(mod(n\\,{step})),scale={SIDE}:{SIDE}:force_original_aspect_ratio=decrease,"
            f"pad={SIDE}:{SIDE}:(ow-iw)/2:(oh-ih)/2")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "4",
           "-i", str(ROOT / row["video"]), "-an", "-vf", filt, "-vsync", "0",
           "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    buf = subprocess.check_output(cmd, timeout=180)
    rgb = np.frombuffer(buf, np.uint8).reshape(-1, SIDE, SIDE, 3)
    if len(rgb) != len(ticks):
        raise ValueError(f"Frame mismatch {row['k']}: {len(rgb)} vs {len(ticks)}")
    return rgb.copy(), targets(row, ticks)


def inspect(rows):
    for ds in sorted({r["ds"] for r in rows}):
        rgb, y = clip(next(r for r in rows if r["ds"] == ds), random.Random(42))
        print("PASS: decode", ds, rgb.shape, "targets", y.shape)


def train(rows):
    import torch
    from torch import nn
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    from gptq_base import check_product, load_backbone, load_vision

    torch.manual_seed(42)
    rng = random.Random(42)
    device = "cuda:0"
    model = Path(os.environ["MODEL_ROOT"]) / "int4"
    output = Path(os.environ["RUN_ROOT"]) / "temporal"
    if output.exists():
        raise FileExistsError(f"Use a fresh RUN_ROOT: {output}")
    epochs = int(os.getenv("SFT_EPOCHS", "1"))
    if epochs < 1:
        raise ValueError("SFT_EPOCHS must be positive")
    print(torch.cuda.get_device_name(0), "free GiB", torch.cuda.mem_get_info()[0] / 2**30)
    check_product(device)
    vision = load_vision(model, device)
    backbone = load_backbone(model, device)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompt = tokenizer("Identify the ongoing interaction and its start and end in each frame.\n",
                       return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        prefix = backbone.embed_tokens(prompt).detach()
    net = get_peft_model(backbone, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0., target_modules=["q_proj", "v_proj"]))
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net.train()
    net.print_trainable_parameters()
    dim = backbone.config.hidden_size
    head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 3)).to(device)
    adapters = [p for p in net.parameters() if p.requires_grad]
    variables = adapters + list(head.parameters())
    opt = torch.optim.AdamW([{"params": adapters, "lr": 2e-5},
                             {"params": head.parameters(), "lr": 1e-4}], weight_decay=0.)
    pos = torch.tensor([1., 4., 4.], device=device)
    output.mkdir(parents=True)
    print("Output", output, "training steps", len(rows) * epochs)

    @torch.no_grad()
    def features(rgb):
        # Independent images. Duplicate each frame for the 2-frame temporal patch.
        t = len(rgb)
        side = SIDE // 32
        inputs = torch.from_numpy(rgb).to(device).float().div_(127.5).sub_(1)
        inputs = inputs.reshape(t, side, 2, 16, side, 2, 16, 3)
        patches = inputs.permute(0, 1, 4, 2, 5, 7, 3, 6).reshape(-1, 3, 1, 16, 16)
        patches = patches.expand(-1, -1, 2, -1, -1).contiguous().flatten(1)
        grid = torch.tensor([[1, side * 2, side * 2]] * t, device=device)
        merged = vision(patches, grid_thw=grid, return_dict=True).pooler_output
        spatial = merged.view(t, side, side, dim).permute(0, 3, 1, 2)
        pooled = F.adaptive_avg_pool2d(spatial.float(), (2, 2))
        return pooled.permute(0, 2, 3, 1).reshape(1, t * 4, dim).to(prefix.dtype)

    def checkpoint(step):
        folder = output / f"step-{step:06d}"
        folder.mkdir()
        net.save_pretrained(folder / "adapter", save_embedding_layers=False)
        torch.save(head.state_dict(), folder / "head.pt")
        meta = dict(step=step, frames=FRAMES, image_size=SIDE, labels=["active", "start", "end"],
                    revision=json.loads((model / ".verified.json").read_text())["revision"])
        (folder / "READY").write_text(json.dumps(meta))
        print("Checkpoint", folder)

    step = 0
    for epoch in range(epochs):
        rng.shuffle(rows)
        for row in rows:
            start = time.monotonic()
            rgb, y = clip(row, rng)
            inputs = torch.cat([prefix, features(rgb)], dim=1)
            opt.zero_grad(set_to_none=True)
            hidden = net(inputs_embeds=inputs, use_cache=False, return_dict=True).last_hidden_state
            logits = head(hidden[0, prefix.shape[1] + 3::4].float())
            loss = F.binary_cross_entropy_with_logits(
                logits, torch.from_numpy(y).to(device), pos_weight=pos)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite temporal loss")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(variables, 1., error_if_nonfinite=True)
            if not step:
                tracked = [p for p in adapters if p.grad is not None and p.grad.abs().max() > 0]
                if not tracked:
                    raise RuntimeError("No nonzero LoRA gradients")
                before = tracked[0].detach().clone()
                old_head = head[-1].weight.detach().clone()
            opt.step()
            if not step and (torch.equal(before, tracked[0]) or torch.equal(old_head, head[-1].weight)):
                raise RuntimeError("LoRA or temporal head did not change")
            step += 1
            print(f"SFT step={step} epoch={epoch+1} ds={row['ds']} loss={loss.item():.6f} "
                  f"grad={norm.item():.4f} peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f} "
                  f"seconds={time.monotonic()-start:.2f}")
            if step == 1 or step % 250 == 0 or step == len(rows) * epochs:
                checkpoint(step)


if __name__ == "__main__":
    records = dataset()
    if "--inspect" in sys.argv:
        inspect(records)
    else:
        train(records)
