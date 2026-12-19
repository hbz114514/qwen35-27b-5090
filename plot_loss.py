"""Export temporal SFT training loss from a snapshot of the live log."""
import argparse
import csv
import math
import re
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


def export(log, out, window):
    if window < 1:
        raise ValueError("Window must be positive")
    pattern = re.compile(r"SFT step=(\d+) epoch=(\d+) ds=(\w+) loss=(\S+) grad=")
    rows = []
    # Read once so all exports refer to the same step, even during training.
    for step, epoch, ds, value in pattern.findall(log.read_text(errors="replace")):
        step, value = int(step), float(value)
        if step != len(rows) + 1 or not math.isfinite(value):
            raise ValueError(f"Expected step {len(rows)+1}, got step {step} with loss {value}")
        rows.append((step, int(epoch), ds, value))
    if not rows:
        raise ValueError(f"No SFT steps found in {log}")
    x = [r[0] for r in rows]
    y = [r[3] for r in rows]
    avg = [mean(y[i-window:i]) if i >= window else None for i in x]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "loss.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", "dataset", "loss", f"mean_{window}"])
        for row, m in zip(rows, avg):
            writer.writerow([*row[:3], f"{row[3]:.6f}", "" if m is None else f"{m:.8f}"])

    navy, teal, muted = "#132e47", "#00796f", "#48647c"
    fig, ax = plt.subplots(figsize=(12, 6.4))
    fig.subplots_adjust(left=.085, right=.963, bottom=.16, top=.775)
    fig.text(.085, .907, "Temporal SFT    /    Training loss", fontsize=21,
             color=navy, weight="bold")
    fig.text(.085, .847, f"Qwen3.5-27B   •   INT4 LoRA    /    Steps 1–{len(x):,}    /    Weighted binary cross-entropy",
             color=muted, fontsize=11)
    ax.plot(x, y, color="#9dbbd5", linewidth=.85, alpha=.85, label="Per step")
    if avg[-1] is not None:
        ax.plot(x, avg, color=teal, linewidth=2.2, label=f"{window}-step trailing mean")
        ax.scatter(x[-1], avg[-1], color=teal, s=32, zorder=4)
        fig.text(.963, .909, f"{avg[-1]:.4f}", ha="right", color=teal, weight="bold", fontsize=20)
        fig.text(.963, .847, f"Latest {window}-step mean", ha="right", color=muted, fontsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce6ee", linewidth=.8)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.set_ylim(bottom=0, top=max(y)*1.08)
    ax.set_xlim(0, len(x)*1.015)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(colors=muted, length=0, pad=8)
    ax.set_xlabel("Training step", labelpad=10, color=navy)
    ax.set_ylabel("Loss", labelpad=10, color=navy)
    fig.legend(loc="lower center", bbox_to_anchor=(.52, .002), ncol=2, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"loss.{ext}", dpi=180)
    plt.close(fig)
    print(f"Exported {len(x)} consecutive steps to {out.resolve()}")
    for n in sorted({window, 100}):
        if n <= len(y):
            print(f"{n} steps: first={mean(y[:n]):.6f} latest={mean(y[-n:]):.6f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", nargs="?", type=Path, default=Path("resume1.log"))
    p.add_argument("--out", type=Path, default=Path("loss_report"))
    p.add_argument("--window", type=int, default=50)
    args = p.parse_args()
    export(args.log, args.out, args.window)
