"""Choose one shared decoder on automatic validation only."""
import json
import sys
from pathlib import Path
from itertools import product
from collections import defaultdict
import numpy as np
from evaluate_temporal import measure, summary, decode


def tune(folder):
    meta = json.loads((folder/"metrics.json").read_text())
    if meta["limit"]:
        raise ValueError("Use a full validation run")
    groups = defaultdict(list)
    with (folder/"predictions.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["part"]!="val":
                raise ValueError("Only automatic val is allowed")
            groups[r["ds"]].append((r,np.asarray(r.pop("prob"))))
    if {k:len(v) for k,v in groups.items()}!={"A":29,"T":203}:
        raise ValueError("Incomplete frozen validation split")
    grid = []
    for threshold,duration,radius in product((.3,.4,.5,.6,.7),(1,5,10),(0,5)):
        metrics = {k:summary([measure(r,decode(p,threshold,duration,radius)) for r,p in v])
                   for k,v in groups.items()}
        score = np.mean([m[key] for m in metrics.values()
                         for key in ("active_f1","interval50_f1","start5_f1","end5_f1")])
        grid.append(dict(score=float(score),threshold=threshold,minimum=duration,radius=radius,metrics=metrics))
    grid.sort(key=lambda r:r["score"],reverse=True)
    (folder/"grid.json").write_text(json.dumps(grid,indent=2))
    best = grid[0]
    line = "export ACTIVE_THRESHOLD={threshold} MIN_DURATION={minimum} REFINE_RADIUS={radius}".format(**best)
    (folder/"decoder.env").write_text(line+"\n")
    print(line)


if __name__=="__main__":
    tune(Path(sys.argv[1]))
