"""Training-only sampling and numerical targets."""
import csv
import os
import random
from functools import lru_cache
import numpy as np


def safe(root, name):
    p = (root / name).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError(f"Invalid archive path: {p}")
    return p


def settings():
    cfg = dict(seed=int(os.getenv("SFT_SEED", "42")),
               sampling=os.getenv("SAMPLING", "balanced"),
               arctic=float(os.getenv("ARCTIC_SHARE",".25")),
               zero=float(os.getenv("ZERO_WEIGHT", ".25")),
               mask=os.getenv("MASK_OPEN", "1") == "1",
               motion=float(os.getenv("MOTION_WEIGHT", "0")),
               semantic=float(os.getenv("SEMANTIC_WEIGHT", "0")),
               boundary=float(os.getenv("BOUNDARY_WEIGHT", "4")))
    if not 0 < cfg["arctic"] < 1:
        raise ValueError("ARCTIC_SHARE must be between zero and one")
    if cfg["sampling"] not in ("record", "balanced", "sequence"):
        raise ValueError("SAMPLING must be record, balanced or sequence")
    if not 0 <= cfg["zero"] <= 1 or not all(0 <= cfg[k] < np.inf for k in ("motion","semantic","boundary")):
        raise ValueError("Invalid weights")
    return cfg


def schedule(rows, cfg, epoch):
    rng = random.Random(cfg["seed"] + epoch)
    eligible = [r for r in rows if r["intervals"] or cfg["zero"]]
    groups = {}
    for r in eligible:
        groups.setdefault((r["ds"], r["seq"]), []).append(r)
    if cfg["sampling"] == "balanced":
        # Guarantee at least one pass over both sequence pools.
        result = []
        a = sum(d=="A" for d,_ in groups)
        share = cfg["arctic"]
        size_all = int(np.ceil(max(a/share,(len(groups)-a)/(1-share))))
        a_size = round(size_all*share)
        for ds, size in (("T",size_all-a_size),("A",a_size)):
            pool = [v for (d, _), v in groups.items() if d == ds]
            if not pool:
                raise ValueError(f"No eligible {ds} sequences")
            for i in range(size):
                if i % len(pool) == 0:
                    rng.shuffle(pool)
                result.append(rng.choice(pool[i % len(pool)]))
    elif cfg["sampling"] == "sequence":
        result = [rng.choice(v) for v in groups.values()]
    else:
        result = eligible
    rng.shuffle(result)
    return result


def weights(row, ticks, y, cfg):
    w = np.ones_like(y)
    if cfg["mask"]:
        for a, b, left, right in row["intervals"]:
            for j, x, missing in ((1,a,left), (2,b,right)):
                if missing:
                    w[(np.abs(ticks-x) <= 12) & (y[:,j] < np.exp(-4.5)), j] = 0
    return w


class Auxiliary:
    def __init__(self, root, rows):
        self.root = root
        self.index = {}
        for ds, name in (("T","TACO"), ("A","ARCTIC")):
            with safe(root, f"index/{name}.csv").open(encoding="utf-8-sig", newline="") as f:
                self.index.update({(ds,r["sequence"]):r for r in csv.DictReader(f)})
        self.classes = sorted({self.label(r) for r in rows if r["ds"] == "T"})

    def label(self, row):
        return self.index["T",row["seq"]]["triplet"]

    @lru_cache(maxsize=128)
    def trajectory(self, ds, seq, video, n):
        item = self.index[ds,seq]
        def load(k):
            return np.load(safe(self.root, item[k]), allow_pickle=False)
        if ds == "A":
            if video != item["video_09"]:
                return None
            with load("track_04") as f:
                ids = f["source_frame_ids"]
                q = f["q"].astype(float)
                if q.shape != (n,1) or len(ids) != n or not np.all(np.diff(ids)>0):
                    raise ValueError(seq)
                return q
        with load("pose") as f:
            valid = f["valid"].astype(bool).reshape(-1)
            if len(valid) != n or not np.array_equal(f["frames"], np.arange(n)):
                raise ValueError(seq)
        tool, target = load("tool"), load("target")
        if tool.shape != (n,4,4) or target.shape != tool.shape:
            raise ValueError(seq)
        # Tool translation in target coordinates, in metres.
        valid &= np.isfinite(tool).all((1,2)) & np.isfinite(target).all((1,2))
        rel = np.full((n,3), np.nan)
        rel[valid] = np.linalg.solve(target[valid], tool[valid])[:,:3,3]
        return rel

    def motion(self, row, ticks):
        tr = self.trajectory(row["ds"], row["seq"], row["video"], row["n"])
        if tr is None:
            return None
        # Magnitude relative to typical nonzero change in this sequence.
        stride = row["step"]
        d = np.linalg.norm(tr[stride:]-tr[:-stride], axis=1)
        finite = d[np.isfinite(d) & (d>1e-8)]
        scale = np.median(finite) if len(finite) else 1.
        return np.log1p(d[ticks[:-1]] / scale).astype("float32")
