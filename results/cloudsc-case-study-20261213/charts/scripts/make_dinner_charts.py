"""Charts from run_dinner.sh: roofline with measured ceilings (1), FP32 vs FP64 from one job (13), skip potential (22)."""
import runpy
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np

with mock.patch.object(plt.Figure, "savefig"):          # reuse make_charts' constants, style and helpers, write nothing
    g = runpy.run_path("make_charts.py")
(PEAK_FP64, PEAK_BW, AI, AI_NEW, G_PROF_OLD, G_PROF_NEW, hbar, title, BLUE, GRAY, INK, INK2, GRID, AXIS) = (
    g[k] for k in ("PEAK_FP64", "PEAK_BW", "AI", "AI_NEW", "G_PROF_OLD", "G_PROF_NEW", "hbar", "title", "BLUE",
                   "GRAY", "INK", "INK2", "GRID", "AXIS"))

# results_dinner/micro_roofline.txt and fp32_vs_fp64.csv (one job)
MEAS_FP64, MEAS_BW = 332.9, 383.1                       # GFLOP/s (FMA chains), GB/s (device copy, read + write)
T64, T32 = 512.03, 54.67                                # ms, XL, median of 2 interleaved rounds each

# 1. Roofline at XL, with the measured ceilings next to the spec ones
fig, ax = plt.subplots(figsize=(8, 4.8))
x = np.logspace(-1, 2, 400)
ax.plot(x, np.minimum(PEAK_FP64, PEAK_BW * x), color=INK2, linewidth=2, zorder=2)
ax.plot(x, np.minimum(MEAS_FP64, MEAS_BW * x), color=INK2, linewidth=1.4, linestyle=(0, (4, 3)), zorder=2)
ridge = PEAK_FP64 / PEAK_BW
ax.axvline(ridge, color=AXIS, linestyle=(0, (3, 3)), linewidth=1, zorder=1)
ax.scatter([AI], [G_PROF_OLD], s=90, color=GRAY, zorder=4, edgecolors="white", linewidths=2)
ax.scatter([AI_NEW], [G_PROF_NEW], s=90, color=BLUE, zorder=5, edgecolors="white", linewidths=2)
ax.annotate(f"1 launch (persistent): {G_PROF_NEW:.0f} GFLOP/s", (AI_NEW, G_PROF_NEW), xytext=(14, -2),
            textcoords="offset points", fontsize=12, color=INK)
ax.annotate(f"16 launches: {G_PROF_OLD:.0f} GFLOP/s", (AI, G_PROF_OLD), xytext=(14, -22),
            textcoords="offset points", fontsize=12, color=INK2)
ax.text(30, PEAK_FP64 * 1.12, f"FP64 peak, spec: {PEAK_FP64:.0f} GFLOP/s", fontsize=12, color=INK2, ha="center")
ax.text(1.15, MEAS_FP64 * 0.78, f"measured: {MEAS_FP64:.0f}", fontsize=11.5, color=INK2, ha="left")
ax.text(0.2, 30, f"memory bandwidth\nspec {PEAK_BW:.0f} GB/s\nmeasured {MEAS_BW:.0f} (dashed)", fontsize=11.5,
        color=INK2)
ax.text(ridge * 1.08, 12, f"ridge {ridge:.2f}", fontsize=11, color=INK2)
ax.text(0.02, 0.97, "Points: Nsight Compute, clock locked at 2.57 GHz. Dashed: measured with micro-benchmarks",
        transform=ax.transAxes, fontsize=10, color=INK2, ha="left", va="top")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.1, 100); ax.set_ylim(10, 800)
ax.set_xlabel("Arithmetic intensity (FP64 FLOP per DRAM byte)")
ax.set_ylabel("Performance (GFLOP/s)")
ax.grid(which="major", color=GRID, linewidth=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
title(ax, "FP64 roofline, RTX 5060 Ti, preset XL",
      f"Compute-bound: {G_PROF_NEW / MEAS_FP64:.0%} of the measured FP64 peak with one launch "
      f"({G_PROF_OLD / MEAS_FP64:.0%} with 16)")
fig.savefig("charts/1_roofline.png"); plt.close(fig)

# 13. Same kernel in FP32, same job
fig, ax = plt.subplots(figsize=(8, 3.0))
hbar(ax, ["FP64, 1 launch (the benchmark)", "FP32, same kernel"], [T64, T32], [GRAY, BLUE], lambda v: f"{v:.0f} ms", 700,
     "Time per call at preset XL (ms), same job")
title(ax, f"The same Triton kernel in FP32 is {T64 / T32:.1f}x faster",
      f"Measured FMA peaks: FP32 is {22236.6 / MEAS_FP64:.0f}x FP64 on this GPU, so most of the FP64 time is the hardware")
fig.savefig("charts/13_fp32_time.png"); plt.close(fig)

# 22. Where a warp-wide skip would pay (results_dinner/skip_xl.csv; time shares from chart 10)
rows = [  # section (share of time), share of (warp, level) steps where no column of the warp needs it
    ("Sink limiter, 25 species blocks (22%)", 68.3),
    ("Rain evaporation (12%)", 1.3),
    ("Deposition, WBF (9%)", 0.0),
    ("Freezing of rain (5%)", 32.2),
    ("Implicit 5x5 solve (5%)", 49.6),
    ("Snow evaporation (4%)", 1.3),
    ("Riming (4%)", 1.3),
    ("Snow autoconversion (3%)", 0.0),
]
fig, ax = plt.subplots(figsize=(8, 4.4))
hbar(ax, [r[0] for r in rows], [r[1] for r in rows], [BLUE] + [GRAY] * (len(rows) - 1), lambda v: f"{v:.0f}%", 100,
     "Steps in which none of the warp's 32 columns needs the block (%)")
title(ax, "A warp-wide skip would pay mainly in the sink limiter",
      "XL, synthetic data; (share of runtime) per section. Rain evaporation is needed almost everywhere")
fig.savefig("charts/22_skip_potential.png"); plt.close(fig)
print("wrote charts 1, 13, 22")
