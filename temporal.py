"""Temporal SFT on RGB clips with interval supervision. Read-only archive."""
import collections
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from supervision import settings, schedule, weights, Auxiliary

SIDE = 256
FRAMES = 16
ROOT = Path(os.environ["TEMPORAL_ROOT"]).resolve()


def manifest():
    labels = list(ROOT.glob("Experiments/*/qwen_time_*/labels.json"))
    if len(labels) != 1:
        raise ValueError(f"Expected one temporal labels.json, found {len(labels)}")
    records = json.loads(labels[0].read_text(encoding="utf-8"))
    return records


def dataset():
    records = manifest()
    rows = [r for r in records if r["part"] == "train" and r["ds"] in ("T", "A")]
    held = {(r["ds"], r["seq"]) for r in records if r["part"] != "train"}
    if not rows or any((r["ds"], r["seq"]) in held for r in rows):
        raise ValueError("Empty train split or sequence leakage")
    with (ROOT/"TACO/human/labels.jsonl").open(encoding="utf-8-sig") as f:
        excluded = {json.loads(line)["sequence"] for line in f}
    if any(r["ds"]=="T" and r["seq"] in excluded for r in rows):
        raise ValueError("Human TACO sequence in training")
    counts = collections.Counter()
    for r in rows:
        path = (ROOT / r["video"]).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise FileNotFoundError(path)
        if r["n"] < 1 or r["step"] < 1:
            raise ValueError(f"Invalid length/stride: {r['k']}")
        for start, stop, left, right in r["intervals"]:
            if not (math.isfinite(start) and math.isfinite(stop) and 0 <= start < stop <= r["n"]):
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


def sample(row, rng, mask=False):
    step, n = row["step"], row["n"]
    end = max(0, n - 1 - step * (FRAMES - 1))
    first = rng.randint(0, end)
    if row["intervals"] and rng.random() < 0.7:
        possible = [[v for v, missing in zip(i[:2],i[2:]) if not mask or not missing]
                    for i in row["intervals"]]
        if not any(possible):
            return np.arange(first,min(n,first+step*FRAMES),step)
        interval = rng.choice([i for i in possible if i])
        first = min(end, max(0, int(rng.choice(interval[:2])) - rng.randrange(FRAMES) * step))
    ticks = np.arange(first, min(n, first + step * FRAMES), step)
    return ticks


def clip(row, rng):
    ticks = sample(row,rng)
    return decode_rgb(row,ticks), targets(row,ticks)


@lru_cache(maxsize=1)
def sync_args():
    help_text = subprocess.check_output(["ffmpeg","-hide_banner","-h","full"],stderr=subprocess.STDOUT)
    return ["-fps_mode","passthrough"] if b"-fps_mode" in help_text else ["-vsync","0"]


def decode_rgb(row, ticks):
    first, step = ticks[0], row["step"]
    filt = (f"trim=start_frame={first}:end_frame={ticks[-1]+1},"
            f"select=not(mod(n\\,{step})),scale={SIDE}:{SIDE}:force_original_aspect_ratio=decrease,"
            f"pad={SIDE}:{SIDE}:(ow-iw)/2:(oh-ih)/2")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "4",
           "-i", str(ROOT / row["video"]), "-an", "-vf", filt, *sync_args(),
           "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    buf = subprocess.check_output(cmd, timeout=180)
    rgb = np.frombuffer(buf, np.uint8).reshape(-1, SIDE, SIDE, 3)
    if len(rgb) != len(ticks):
        raise ValueError(f"Frame mismatch {row['k']}: {len(rgb)} vs {len(ticks)}")
    return rgb.copy()


def inspect(rows):
    for ds in sorted({r["ds"] for r in rows}):
        rgb, y = clip(next(r for r in rows if r["ds"] == ds), random.Random(42))
        print("PASS: decode", ds, rgb.shape, "targets", y.shape)


def train(rows, mode='train'):
    import torch
    from torch import nn
    import torch.nn.functional as F
    from peft import PeftModel, LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    from gptq_base import check_product, load_backbone, load_vision

    cfg = settings()
    torch.manual_seed(cfg["seed"])
    training = mode == "train"
    v3 = os.getenv("SFT_V3")=="1" if training else mode=="affordance"
    resume = os.getenv("SFT_RESUME")
    init = os.getenv("SFT_INIT")
    if training and resume and init:
        raise ValueError("Choose either SFT_INIT or SFT_RESUME")
    source = (resume or init) if training else os.environ["SFT_CHECKPOINT"]
    device = "cuda:0"
    model = Path(os.environ["MODEL_ROOT"]) / "int4"
    output = Path(os.environ["RUN_ROOT"]) / ("temporal" if training else mode)
    if output.exists():
        raise FileExistsError(f"Use a fresh RUN_ROOT: {output}")
    epochs = int(os.getenv("SFT_EPOCHS", "1"))
    if epochs < 1:
        raise ValueError("SFT_EPOCHS must be positive")
    revision = json.loads((model / ".verified.json").read_text())["revision"]
    if source:
        folder = Path(source).resolve()
        meta = json.loads((folder/"READY").read_text())
        if (meta["revision"],meta["frames"],meta["image_size"],meta["labels"]) != (
                revision,FRAMES,SIDE,["active","start","end"]):
            raise ValueError("Checkpoint/base mismatch")
    print(torch.cuda.get_device_name(0), "free GiB", torch.cuda.mem_get_info()[0] / 2**30)
    check_product(device)
    vision = load_vision(model, device)
    backbone = load_backbone(model, device)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompt = tokenizer("Identify the ongoing interaction and its start and end in each frame.\n",
                       return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        prefix = backbone.embed_tokens(prompt).detach()
    if source:
        net = PeftModel.from_pretrained(backbone,str(folder/"adapter"),is_trainable=training)
    else:
        net = get_peft_model(backbone, LoraConfig(
            r=8, lora_alpha=16, lora_dropout=0., target_modules=["q_proj","v_proj"]))
    dim = backbone.config.hidden_size
    def make_head(size):
        return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim,size)).to(device)
    head = make_head(3)
    if source:
        head.load_state_dict(torch.load(folder/"head.pt",map_location="cpu",weights_only=True))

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
        tokens = pooled.permute(0,2,3,1).reshape(1,t*4,dim).to(prefix.dtype)
        return tokens,spatial.permute(0,2,3,1)

    def encode(rgb):
        tokens,spatial = features(rgb)
        inputs = torch.cat([prefix,tokens],dim=1)
        hidden = net(inputs_embeds=inputs,use_cache=False,return_dict=True).last_hidden_state
        return hidden[0,prefix.shape[1]+3::4].float(),spatial

    extras = []
    if not training and mode=="replay":
        v3 = "interaction" in meta.get("config",{})
    if v3:
        from affordance_data import Labels,extra_rows
        from affordance import Interaction,extra_rgb,epoch_rows,evaluate as evaluate_interaction
        data = Labels(ROOT,rows if training else dataset())
        interaction = Interaction(dim,data.vocab,data.levels).to(device)
        cfg["interaction"] = dict(version=3,vocab=data.vocab,levels=data.levels)
        if training:
            extras = extra_rows(ROOT,manifest(),"train")
            cfg["interaction_weight"] = float(os.getenv("INTERACTION_WEIGHT",".2"))
            if not 0 < cfg["interaction_weight"] <= 10:
                raise ValueError("Invalid interaction weight")
        elif meta.get("config",{}).get("interaction")!=cfg["interaction"]:
            raise ValueError("Expected V3 checkpoint with matching vocab and rubrics")
        if source and not resume and (not training or "interaction" in meta.get("config",{})):
            if meta.get("config",{}).get("interaction")!=cfg["interaction"]:
                raise ValueError("Incompatible interaction heads")
            interaction.load_state_dict(torch.load(folder/"interaction.pt",map_location="cpu",weights_only=True))
    if not training:
        from evaluate_temporal import evaluate, replay
        net.eval()
        head.eval()
        if v3:
            interaction.eval()
        if mode=="affordance":
            return evaluate_interaction(ROOT,manifest(),output,encode,interaction,data,decode_rgb,
                                        sync_args(),source,int(os.getenv("EVAL_LIMIT","0")))
        @torch.inference_mode()
        def forward(rgb):
            z,spatial = encode(rgb)
            return head(z).sigmoid().cpu().numpy()
        @torch.inference_mode()
        def locate(rgb):
            z,spatial = encode(rgb)
            h = interaction.shared(z)
            logits = interaction.maps(h,spatial)
            centres = interaction.centres(logits)
            return centres.cpu().numpy()
        if mode=="replay":
            return replay(os.environ["TRIAL_DIR"],output,forward,source,locate if v3 else None)
        return evaluate(ROOT,manifest(),output,forward,decode_rgb,source)

    import hashlib
    cfg["manifest"] = hashlib.sha256(json.dumps(rows+extras,sort_keys=True).encode()).hexdigest()
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net.train()
    net.print_trainable_parameters()
    aux = nn.ModuleDict()
    if cfg["motion"] or cfg["semantic"]:
        if not v3:
            data = Auxiliary(ROOT,rows)
        cfg["classes"] = data.classes
        if cfg["motion"]:
            for ds in ("T","A"):
                aux[ds] = make_head(1)
        if cfg["semantic"]:
            aux["triplet"] = make_head(len(data.classes))
    if v3:
        aux["interaction"] = interaction
    adapters = [p for p in net.parameters() if p.requires_grad]
    heads = list(head.parameters()) + list(aux.parameters())
    variables = adapters + heads
    opt = torch.optim.AdamW([{"params": adapters, "lr": 2e-5},
                             {"params": heads, "lr": 1e-4}], weight_decay=0.)
    pos = torch.tensor([1.,cfg["boundary"],cfg["boundary"]],device=device)
    step = 0
    if resume:
        if meta.get("config") != cfg:
            raise ValueError("Resume requires identical data, training version and settings")
        state = torch.load(folder/"training.pt",map_location="cpu",weights_only=True)
        aux.load_state_dict(state["aux"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])
        step = meta["step"]
        del state
    def plan(epoch):
        return epoch_rows(rows,extras,cfg,epoch) if v3 else schedule(rows,cfg,epoch)
    per_epoch = len(plan(0))
    total = min(per_epoch*epochs,int(os.getenv("MAX_STEPS",str(per_epoch*epochs))))
    every = int(os.getenv("SAVE_EVERY","250"))
    if step>=total or every<1:
        raise ValueError("Check MAX_STEPS, SFT_EPOCHS and SAVE_EVERY")
    output.mkdir(parents=True)
    (output/"config.json").write_text(json.dumps(dict(cfg,source=source,total=total),indent=2))
    print("Output",output,"training steps",total,"starting at",step)

    def checkpoint(step):
        dest = output / f"step-{step:06d}"
        dest.mkdir()
        net.save_pretrained(dest/"adapter",save_embedding_layers=False)
        torch.save(head.state_dict(),dest/"head.pt")
        if v3:
            torch.save(interaction.state_dict(),dest/"interaction.pt")
        torch.save(dict(aux=aux.state_dict(),optimizer=opt.state_dict(),cpu=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state()),dest/"training.pt")
        info = dict(step=step,frames=FRAMES,image_size=SIDE,labels=["active","start","end"],
                    revision=revision,config=cfg)
        (dest/"READY.tmp").write_text(json.dumps(info))
        (dest/"READY.tmp").replace(dest/"READY")
        print("Checkpoint",dest)

    for epoch in range(step//per_epoch,epochs):
        for row in plan(epoch)[step%per_epoch:]:
            start = time.monotonic()
            rng = random.Random(cfg["seed"]*1000000007+step)
            opt.zero_grad(set_to_none=True)
            if row["ds"] in ("Q","R"):
                rgb = extra_rgb(ROOT,row,sync_args())
                z,spatial = encode(rgb)
                loss,metrics = interaction.losses(z,spatial,row,{})
                log = dict(k=row["k"],ds=row["ds"],**metrics)
            else:
                ticks = sample(row,rng,cfg["mask"])
                y = targets(row,ticks)
                rgb = decode_rgb(row,ticks)
                z,spatial = encode(rgb)
                logits = head(z)
                w = torch.from_numpy(weights(row,ticks,y,cfg)).to(device)
                bce = F.binary_cross_entropy_with_logits(logits,torch.from_numpy(y).to(device),
                                                         pos_weight=pos,reduction="none")
                loss = (bce*w).sum()/w.sum().clamp_min(1)
                if not row["intervals"]:
                    loss = loss*cfg["zero"]
                log = dict(k=row["k"],ds=row["ds"],ticks=ticks.tolist(),temporal=loss.item(),
                           masked=int((w==0).sum()),positive=y.sum(0).tolist())
                if cfg["motion"]:
                    values = data.motion(row,ticks)
                    if values is not None and np.isfinite(values).any():
                        target = torch.from_numpy(values).to(device)
                        valid = target.isfinite()
                        pred = aux[row["ds"]](z[1:]).flatten()
                        motion = F.smooth_l1_loss(pred[valid],target[valid])
                        loss = loss + cfg["motion"]*motion
                        log.update(motion=motion.item(),motion_count=int(valid.sum()))
                if cfg["semantic"] and row["ds"]=="T":
                    label = data.classes.index(data.label(row))
                    semantic = F.cross_entropy(aux["triplet"](z[-1:]),torch.tensor([label],device=device))
                    loss = loss + cfg["semantic"]*semantic
                    log.update(semantic=semantic.item())
                if v3:
                    extra,metrics = interaction.losses(z,spatial,row,data.targets(row,ticks))
                    loss = loss + cfg["interaction_weight"]*extra
                    log.update(metrics)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite temporal loss")
            loss.backward()
            if v3 and metrics:
                grads = [p.grad for p in interaction.parameters() if p.grad is not None]
                if not grads:
                    raise RuntimeError("Missing interaction gradients")
                log["interaction_grad"] = float(torch.stack([g.detach().norm() for g in grads]).norm())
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
            with (output/"train.jsonl").open("a") as f:
                print(json.dumps(dict(log,step=step,epoch=epoch+1,loss=loss.item(),grad=norm.item())),file=f)
            if step == 1 or step % every == 0 or step == total:
                checkpoint(step)
            if step == total:
                return


if __name__ == "__main__":
    if "--inspect" in sys.argv:
        inspect(dataset())
    elif "--affordance" in sys.argv:
        train([], "affordance")
    elif "--eval" in sys.argv or "--replay" in sys.argv:
        train([], "eval" if "--eval" in sys.argv else "replay")
    else:
        train(dataset())
