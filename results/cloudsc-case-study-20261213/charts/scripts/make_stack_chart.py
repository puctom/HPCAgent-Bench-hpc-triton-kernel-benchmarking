"""Slide chart: both changes stacked, from one job (run_stack.sh: three versions interleaved, three rounds, preset XL)."""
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
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.25,
})

rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results/stack.csv")))
order = ["16 launches", "1 launch", "1 launch + safe division"]
runs = {k: [float(r["median_ms"]) for r in rows if r["label"] == k] for k in order}
t = [statistics.median(runs[k]) for k in order]
spread = max((max(v) - min(v)) / statistics.median(v) for v in runs.values())
labels = ["16 launches (original)", "1 launch (persistent)", "1 launch + safe division"]

fig, ax = plt.subplots(figsize=(8, 3.4))
y = np.arange(3)[::-1]
ax.barh(y, t, height=0.55, color=[GRAY, GRAY, BLUE], zorder=3)
for yi, v in zip(y, t):
    ax.text(v + 9, yi, f"{v:.0f} ms", va="center", fontsize=13, color=INK)
for i in (1, 2):  # step from the bar above
    d = 1 - t[i] / t[i - 1]
    ax.annotate("", xy=(t[i], y[i] + 0.3), xytext=(t[i - 1], y[i - 1] - 0.3),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.0, shrinkA=0, shrinkB=0))
    ax.text(t[i - 1] + 55, (y[i] + y[i - 1]) / 2, f"−{d:.0%}", va="center", fontsize=12.5, color=INK2)
ax.set_yticks(y, labels, fontsize=13, color=INK)
ax.set_xlim(0, 760)
ax.set_xlabel("Time per call at preset XL (ms), one job")
ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)

h = fig.get_figheight()
fig.subplots_adjust(top=1 - 1.0 / h)
fig.canvas.draw()
x0 = fig.transFigure.inverted().transform((ax.get_tightbbox(fig.canvas.get_renderer()).x0, 0))[0]
fig.text(x0, 1 - 0.18 / h, f"Both changes together: {t[0]:.0f} → {t[2]:.0f} ms (−{1 - t[2] / t[0]:.0%})",
         fontsize=16, color=INK, va="top", ha="left")
fig.text(x0, 1 - 0.55 / h, f"Same job, the three versions interleaved over 3 rounds; rounds agree within "
         f"{spread:.1%}", fontsize=12, color=INK2, va="top", ha="left")
fig.savefig("charts/21_stacked_gains.png")
print([round(v, 1) for v in t], f"steps -{1 - t[1] / t[0]:.1%} -{1 - t[2] / t[1]:.1%} total -{1 - t[2] / t[0]:.1%}")
