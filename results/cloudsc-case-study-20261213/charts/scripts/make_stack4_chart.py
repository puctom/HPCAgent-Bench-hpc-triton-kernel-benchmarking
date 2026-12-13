"""Slide chart: the three changes stacked (preset XL).

    python make_stack4_chart.py results/stack.csv          # 3 versions measured, skip step applied as a ratio
    python make_stack4_chart.py results_final/stack4.csv   # all 4 versions measured in one job

With the 3-version file the last bar is the 3rd version times the skip check's ratio from results_skip/timing.csv
(same job there: 402.1 / 465.5 ms), drawn hatched and marked as an estimate.
"""
import csv
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, GRAY = "#257de0", "#ababab"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.25, "hatch.color": "white",
})
SKIP_RATIO = 402.10 / 465.50
order = ["16 launches", "1 launch", "1 launch + safe division", "+ skip check"]
labels = ["16 launches (original)", "1 launch (persistent)", "+ safe division", "+ skip check (sink limiter)"]

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results/stack.csv")))
runs = {k: [float(r["median_ms"]) for r in rows if r["label"] == k] for k in order}
t = [statistics.median(runs[k]) if runs[k] else None for k in order]
estimated = t[3] is None
if estimated:
    t[3] = t[2] * SKIP_RATIO
spread = max((max(v) - min(v)) / statistics.median(v) for v in runs.values() if v)

fig, ax = plt.subplots(figsize=(8, 4.0))
y = np.arange(4)[::-1]
for yi, v, c in zip(y, t, [GRAY, GRAY, GRAY, BLUE]):
    ax.barh(yi, v, height=0.55, color=c, zorder=3, hatch="//" if (estimated and c == BLUE) else None, lw=0)
for i, (yi, v) in enumerate(zip(y, t)):
    ax.text(v + 9, yi, f"{'≈' if (estimated and i == 3) else ''}{v:.0f} ms", va="center", fontsize=13, color=INK)
for i in (1, 2, 3):
    d = 1 - t[i] / t[i - 1]
    ax.annotate("", xy=(t[i], y[i] + 0.3), xytext=(t[i - 1], y[i - 1] - 0.3),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.0, shrinkA=0, shrinkB=0))
    ax.text(t[i - 1] + 62, (y[i] + y[i - 1]) / 2, f"−{d:.0%}", va="center", fontsize=12.5, color=INK2)
ax.set_yticks(y, labels, fontsize=13, color=INK)
ax.set_xlim(0, 780)
ax.set_xlabel("Time per call at preset XL (ms)")
ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)

h = fig.get_figheight()
fig.subplots_adjust(top=1 - 1.0 / h)
fig.canvas.draw()
x0 = fig.transFigure.inverted().transform((ax.get_tightbbox(fig.canvas.get_renderer()).x0, 0))[0]
fig.text(x0, 1 - 0.18 / h, f"Three changes together: {t[0]:.0f} → {t[3]:.0f} ms (−{1 - t[3] / t[0]:.0%})",
         fontsize=16, color=INK, va="top", ha="left")
sub = ("First three measured in one job (rounds within {:.1%}); the skip step (−13.6%) measured in a second job, "
       "applied here" if estimated else "One job, the four versions interleaved over 3 rounds; rounds agree within {:.1%}")
fig.text(x0, 1 - 0.55 / h, sub.format(spread), fontsize=11, color=INK2, va="top", ha="left")
fig.savefig("charts/25_stacked_gains_4.png")
print([round(v, 1) for v in t], "estimated last step" if estimated else "all measured")
