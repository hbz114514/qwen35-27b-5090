"""Check one scripted simulation batch and export a shareable report without Kit logs."""
import csv
import math
import sys
from pathlib import Path
from statistics import mean
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
tasks = ["brush", "door", "tidy"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
fig.subplots_adjust(top=.73, bottom=.19, wspace=.34)
fig.text(.085, .91, "Franka Panda   /   Scripted control trial", weight="bold", fontsize=19)
fig.text(.085, .84, "Headless Isaac Lab    •    Damped least squares    •    One episode per environment    •    No learned policy")
summary = []
files = []
for ax, task in zip(axes, tasks):
    ep = root / f"{task}_episodes.csv"
    trace = root / f"{task}_steps.csv"
    files.extend([ep, trace])
    with ep.open() as f:
        rows = list(csv.DictReader(f))
    with trace.open() as f:
        steps = list(csv.DictReader(f))
    assert len(rows) == len({r["env"] for r in steps}) == len({r["env"] for r in rows}) > 0
    for row in sorted(rows, key=lambda r: int(r["env"])):
        path = [r for r in steps if r["env"] == row["env"]]
        assert [int(r["step"]) for r in path] == list(range(1, int(row["steps"])+1))
        assert math.isclose(sum(float(r["reward"]) for r in path), float(row["return"]), abs_tol=1e-6)
        assert path[-1]["terminated"] == "True" or path[-1]["timeout"] == "True"
        assert int(row["success"]) == (path[-1]["success"] == "True")
        ax.plot([int(r["step"]) for r in path], [float(r["return"]) for r in path],
                label="Env " + row["env"], lw=1.3)
    wins = sum(int(r["success"]) for r in rows)
    timeouts = sum(r["reason"] == "timeout" for r in rows)
    avg = mean(float(r["return"]) for r in rows)
    summary.append([task, "scripted_dls", len(rows), wins, timeouts, len(rows)-wins-timeouts, round(avg, 6)])
    print(*summary[-1])
    ax.set_title(f"{task.title()}   ·   {wins}/{len(rows)} successful", fontsize=12)
    ax.set_xlabel("Control step")
    ax.grid(alpha=.18)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)
axes[0].set_ylabel("Cumulative reward")
axes[-1].legend(fontsize=8)
fig.savefig(root / "returns.png", dpi=175)
with (root / "summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["task", "controller", "episodes", "wins", "timeouts", "failures", "mean_return"])
    writer.writerows(summary)
with ZipFile(root / "report.zip", "w", ZIP_DEFLATED) as z:
    for file in files + [root / "summary.csv", root / "returns.png"]:
        z.write(file, "simulation/" + file.name)
    for ext in ("png", "pdf", "csv"):
        z.write(f"loss_report/loss.{ext}", f"sft/loss.{ext}")
with ZipFile(root / "report.zip") as z:
    assert z.testzip() is None
    print("Verified", len(z.namelist()), "files in", z.filename)
