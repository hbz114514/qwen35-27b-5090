"""Complete a pinned INT4 snapshot with independently verified public files."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from weights import ROOT, SOURCES, verify

manifest = json.loads(Path(__file__).with_name("int4-manifest.json").read_text())
repo, rev = SOURCES["int4"]
folder = ROOT / "int4"


def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    with path.open("rb") as stream:
        if spec["sha256"]:
            return hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]
        digest = hashlib.sha1(f"blob {spec['size']}\0".encode(), usedforsecurity=False)
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
        return digest.hexdigest() == spec["blob"]


def fetch(name):
    spec = manifest["files"][name]
    target = folder / name
    tmp = folder / (name + ".transfer")
    if target.is_symlink() or tmp.is_symlink() or target.parent != folder:
        raise ValueError(name)
    if valid(target, spec):
        print("Reused", name, flush=True)
        return
    urls = [f"https://huggingface.co/{repo}/resolve/{rev}/{name}"]
    if spec["mirror"]:
        urls.insert(0, f"https://modelscope.cn/models/{repo}/resolve/master/{name}")
    for url in urls:
        print("Fetching", name, url.split('/')[2], flush=True)
        for attempt in range(3):
            if valid(tmp, spec):
                break
            if tmp.exists() and tmp.stat().st_size >= spec["size"]:
                tmp.rename(tmp.with_suffix(f".invalid-{time.time_ns()}"))
            result = subprocess.run(["curl", "-q", "-fsSL", "--proto", "=https",
                                     "--connect-timeout", "20", "--speed-limit", "1024",
                                     "--speed-time", "60", "-C", "-", "-o", str(tmp), url])
            if result.returncode == 0:
                break
            if result.returncode in (33, 36) and tmp.exists():
                tmp.rename(tmp.with_suffix(f".partial-{time.time_ns()}"))
            time.sleep(attempt + 1)
        if valid(tmp, spec):
            if target.exists():
                target.rename(target.with_suffix(f".invalid-{time.time_ns()}"))
            tmp.replace(target)
            print("Verified", name, flush=True)
            return
    raise RuntimeError(f"Could not download and verify {name}")


if __name__ == "__main__":
    if (repo, rev) != (manifest["repo"], manifest["revision"]) or folder.is_symlink():
        raise ValueError("Snapshot mismatch")
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(fetch, sorted(manifest["files"], key=lambda n: -(manifest["files"][n]["size"]
                      if not (folder / n).exists() else 0))))
    verify("int4", manifest, full=False)
    marker = folder / ".verified.json"
    temp = folder / f".verified-{os.getpid()}.tmp"
    temp.write_text(json.dumps(manifest))
    temp.replace(marker)
