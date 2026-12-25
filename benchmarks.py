"""Aggregate independent episode CSV files. No Isaac or CUDA dependency."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean
import math
import sys


def aggregate(root):
    groups = defaultdict(list)
    for file in sorted(root.rglob("*_episodes.csv")):
        with file.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(file)
        for r in rows:
            if (r["reason"] not in ("success","failure","timeout") or
                    int(r["success"]) != int(r["reason"]=="success") or
                    not math.isfinite(float(r["return"])) or int(r["steps"])<1):
                raise ValueError(r)
            groups[r["task"],r["controller"],r.get("checkpoint","")].append(r)
    if not groups:
        raise ValueError("Missing episodes")
    with (root/"benchmark.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task","controller","checkpoint","seeds","episodes","wins","timeouts",
                         "failures","success_rate","mean_return","mean_steps"])
        for key, rows in sorted(groups.items()):
            n = len(rows)
            wins = sum(int(r["success"]) for r in rows)
            timeout = sum(r["reason"]=="timeout" for r in rows)
            result = [*key,len({r["seed"] for r in rows}),n,wins,timeout,n-wins-timeout,wins/n,
                      mean(float(r["return"]) for r in rows),mean(int(r["steps"]) for r in rows)]
            writer.writerow(result)
            print(*result)


if __name__=="__main__":
    aggregate(Path(sys.argv[1]))
