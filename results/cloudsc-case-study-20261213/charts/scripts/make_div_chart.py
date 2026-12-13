"""Slide chart 17, relative: hot-site vs all-site safe division, as time saved against the same job's 1-launch baseline."""
import runpy
from unittest import mock

import matplotlib.pyplot as plt

with mock.patch.object(plt.Figure, "savefig"):          # reuse make_charts' style and helpers, write nothing
    g = runpy.run_path("make_charts.py")
hbar, title, GRAY, BLUE, INK2 = (g[k] for k in ("hbar", "title", "GRAY", "BLUE", "INK2"))
BASE, HOT, ALL = 526.6, 494.3, 482.0                    # ms, run_next.sh (one job): baseline, 33 hot sites, all 138
gain = [100 * (1 - HOT / BASE), 100 * (1 - ALL / BASE)]

fig, ax = plt.subplots(figsize=(8, 2.9))
hbar(ax, ["33 hot sites (adopted)", "All 138 sites"], gain, [BLUE, GRAY], lambda v: f"−{v:.1f}%", 14.5,
     "Time saved vs. the 1-launch kernel at preset XL (%), same job")
for yi, note in zip([1, 0], ["bit-identical output, ~3 min compile", "last-bit differences, ~10 min compile"]):
    ax.text(0.25, yi - 0.42, note, fontsize=11.5, color=INK2, va="center")
ax.set_ylim(-0.75, 1.45)
title(ax, "Safe division: the 33 hottest sites give most of the gain",
      "Covering all 138 sites saves a bit more, but breaks bit-identity and the harness's 200 s compile limit")
fig.savefig("charts/17_safe_division.png")
print("wrote charts/17_safe_division.png", [round(x, 1) for x in gain])
