"""Plot matched XL comparisons with the retained bootstrap intervals."""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hpcagent_bench.stats import style

root = Path(sys.argv[1]).resolve()
with (root / "whole-summary.csv").open() as stream:
    rows = [r for r in csv.DictReader(stream) if r["preset"] == "XL" and r["timer"] == "device"]


def label(name):
    if name == "four":
        return "Four rows + dense flux"
    mode = next(part for part in ("eightcompact", "compact", "eight", "tile") if name.startswith(part))
    rows = "Selective eight rows" if mode.startswith("eight") else "Four rows"
    layout = " + compact scratch" if "compact" in mode else ""
    block, warps = name.removeprefix(mode).split("w")
    tile = f" ({block} entries / {warps} warps)" if (block, warps) != ("128", "2") else ""
    return f"{rows} + sparse flux{layout}{tile}"


style.apply()
comparisons = [("Sparse flux", ("r1", "r2")),
               ("Selective eight-row reuse", ("r3", "r4")),
               ("Empty-row compaction", ("r5", "r6"))]
if any(r["round"] in ("r7", "r8") for r in rows):
    comparisons.append(("Independent confirmation", ("r7", "r8")))
    fig, grid = plt.subplots(2, 2, figsize=(12, 6.4), sharex=True)
    panels = grid.ravel()
else:
    fig, panels = plt.subplots(1, 3, figsize=(13.5, 4.2), sharex=True)
for ax, (title, pair) in zip(panels, comparisons, strict=True):
    measurements = [r for r in rows if r["round"] in pair]
    names = list(dict.fromkeys(r["variant"] for r in measurements))
    for row in measurements:
        i = pair.index(row["round"])
        center, low, high = (float(row[k]) for k in ("median_ms", "ci95_low_ms", "ci95_high_ms"))
        y = len(names) - 1 - names.index(row["variant"]) + (0.13 if i == 0 else -0.13)
        ax.errorbar(center, y, xerr=[[center - low], [high - center]],
                    fmt="o" if i == 0 else "s", color=("#174b74", "#ad541c")[i], capsize=3)
        ax.annotate(f"{center:.2f}", (high, y), textcoords="offset points", xytext=(6, 0), va="center")
    ax.set_yticks(range(len(names)), [label(name) for name in reversed(names)], fontsize=9)
    ax.set_ylim(-0.5, max(1, len(names)) - 0.5)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)

low = min(float(r["ci95_low_ms"]) for r in rows)
high = max(float(r["ci95_high_ms"]) for r in rows)
span = max(1, high - low)
panels[-1].set_xlim(low - 0.10 * span, high + 0.30 * span)
fig.suptitle("SeisSol FP32 ordinary calls on one RTX 5060 Ti", x=0.02, ha="left")
fig.supxlabel("Whole-update GPU time (ms)", y=0.065)
fig.text(0.02, 0.02, "XL · 442,500 cells · medians and 95% bootstrap intervals · "
         "20 calls per round · circles and squares show opposite run orders", fontsize=9)
fig.tight_layout(rect=(0, 0.10, 1, 0.92))
fig.savefig(root / "runtime.pdf", bbox_inches="tight")
