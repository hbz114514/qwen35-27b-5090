"""Store two immutable snapshots. Never import torch or instantiate a model."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

SOURCES = {
    "bf16": ("Qwen/Qwen3.5-27B", "81a287ca484a5e71148f5beb7f367bb5286d70f9"),
    "int4": ("Qwen/Qwen3.5-27B-GPTQ-Int4", "8f0c09f227ae570e79617c6d9172b59df9c16081"),
}
ROOT = Path(os.environ["MODEL_ROOT"]).resolve()


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def verify(kind, manifest, full):
    folder = ROOT / kind
    repo, rev = SOURCES[kind]
    require(manifest["repo"] == repo and manifest["revision"] == rev, "Wrong snapshot")
    files = manifest["files"]
    require(any(f.endswith(".safetensors") for f in files), "No weights")
    for name, meta in files.items():
        path = folder / name
        require(path.resolve().is_relative_to(folder) and path.is_file()
                and path.stat().st_size == meta["size"], f"Missing or wrong size: {path}")
        if full and meta["sha256"]:
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            require(digest == meta["sha256"], f"SHA256 mismatch: {path}")
    config = json.loads((folder / "config.json").read_text())
    cfg = config["text_config"]
    quant = config.get("quantization_config") or cfg.get("quantization_config") or {}
    require(config["model_type"] == "qwen3_5", "Unexpected architecture")
    if kind == "int4":
        require(quant.get("bits") == 4 and quant.get("quant_method") == "gptq",
                "Refusing to serve anything except GPTQ INT4")
    else:
        require(not quant and cfg.get("dtype") == "bfloat16", "Expected original BF16")
    print("Verified", repo, rev, folder, flush=True)


def prepare(kind):
    repo, rev = SOURCES[kind]
    folder = ROOT / kind
    marker = folder / ".verified.json"
    if marker.exists():
        verify(kind, json.loads(marker.read_text()), full=True)
        return
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    files = {item.rfilename: {"size": item.size,
                              "sha256": item.lfs.sha256 if item.lfs else None}
             for item in info.siblings}
    manifest = {"repo": repo, "revision": rev, "files": files}
    snapshot_download(repo, revision=rev, local_dir=folder, max_workers=3)
    verify(kind, manifest, full=True)
    temp = marker.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2))
    temp.replace(marker)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["download", "int4", "bf16", "check-int4", "check-bf16"])
    action = parser.parse_args().action
    for name in SOURCES:
        require(not (ROOT / name).is_symlink(), "Use separate real model directories")
    if action in SOURCES:
        prepare(action)
    elif action == "download":
        for name in SOURCES:
            prepare(name)
    else:
        kind = action.removeprefix("check-")
        stamp = ROOT / kind / ".verified.json"
        require(stamp.is_file(), "Run bash deploy.sh download first")
        verify(kind, json.loads(stamp.read_text()), full=False)
