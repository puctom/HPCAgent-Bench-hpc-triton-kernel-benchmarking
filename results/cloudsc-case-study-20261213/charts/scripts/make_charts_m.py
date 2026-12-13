"""Slide charts for the CloudSC monolith Triton study (RTX 5060 Ti, preset M)."""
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

# ---- measurements ----
PEAK_FP64 = 370.0          # GFLOP/s, RTX 5060 Ti (1/64 of FP32)
PEAK_BW = 448.0            # GB/s
T_LAUNCH = 41.42e-3        # s, profiled launch (19,904 columns)
DFMA, DOTHER = 92_124_695, 59_277_574   # warp-level FP64 instructions (ncu)
FLOP = (2 * DFMA + DOTHER) * 32         # all 32 lanes
DRAM = 50.76e9 * T_LAUNCH               # bytes moved (ncu)
COLS_LAUNCH, COLS_M = 19_904, 53_056
COMPULSORY = COLS_LAUNCH * 40_464       # inputs + outputs counted once
gflops = FLOP / T_LAUNCH / 1e9
ai = FLOP / DRAM
t_fp64_M = FLOP * COLS_M / COLS_LAUNCH / (PEAK_FP64 * 1e9) * 1e3
t_mem_M = COLS_M * 40_464 / (PEAK_BW * 1e9) * 1e3
print(f"FLOP launch {FLOP/1e9:.2f} G, {gflops:.0f} GFLOP/s, AI {ai:.2f}, DRAM {DRAM/1e9:.2f} GB, "
      f"FP64 bound M {t_fp64_M:.1f} ms, mem bound M {t_mem_M:.1f} ms, traffic x{DRAM/COMPULSORY:.2f}")


def title(ax, t, sub):
    fig = ax.figure
    h = fig.get_figheight()
    fig.subplots_adjust(top=1 - 1.0 / h)
    fig.canvas.draw()
    x0 = fig.transFigure.inverted().transform((ax.get_tightbbox(fig.canvas.get_renderer()).x0, 0))[0]
    fig.text(x0, 1 - 0.18 / h, t, fontsize=16, color=INK, va="top", ha="left")
    fig.text(x0, 1 - 0.55 / h, sub, fontsize=12, color=INK2, va="top", ha="left")


def hbar(ax, labels, values, colors, fmt, xmax, xlabel):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.55, color=colors, zorder=3)
    for yi, v in zip(y, values):
        ax.text(v + xmax * 0.012, yi, fmt(v), va="center", fontsize=13, color=INK)
    ax.set_yticks(y, labels, fontsize=13, color=INK)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


# 1. Roofline
fig, ax = plt.subplots(figsize=(8, 4.8))
x = np.logspace(-1, 2, 400)
ax.plot(x, np.minimum(PEAK_FP64, PEAK_BW * x), color=INK2, linewidth=2, zorder=2)
ridge = PEAK_FP64 / PEAK_BW
ax.axvline(ridge, color=AXIS, linestyle=(0, (3, 3)), linewidth=1, zorder=1)
ax.scatter([ai], [gflops], s=90, color=BLUE, zorder=4, edgecolors="white", linewidths=2)
ax.annotate(f"Triton kernel\n{gflops:.0f} GFLOP/s at {ai:.1f} FLOP/byte", (ai, gflops), xytext=(14, -34),
            textcoords="offset points", fontsize=12, color=INK)
ax.text(30, PEAK_FP64 * 1.12, f"FP64 peak {PEAK_FP64:.0f} GFLOP/s", fontsize=12, color=INK2, ha="center")
ax.text(0.2, 30, f"memory bandwidth\n{PEAK_BW:.0f} GB/s", fontsize=12, color=INK2)
ax.text(ridge * 1.08, 12, f"ridge {ridge:.2f}", fontsize=11, color=INK2)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.1, 100); ax.set_ylim(10, 800)
ax.set_xlabel("Arithmetic intensity (FP64 FLOP per DRAM byte)")
ax.set_ylabel("Performance (GFLOP/s)")
ax.grid(which="major", color=GRID, linewidth=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
title(ax, "FP64 roofline, RTX 5060 Ti", "The kernel sits right of the ridge: compute-bound, at about half the FP64 peak")
fig.savefig("charts/1_roofline.png"); plt.close(fig)

# 2. Time at M against the two lower bounds
fig, ax = plt.subplots(figsize=(8, 3.6))
hbar(ax, ["Memory lower bound", "FP64 lower bound", "Triton (measured)"], [t_mem_M, t_fp64_M, 101.3],
     [GRAY, GRAY, BLUE], lambda v: f"{v:.1f} ms" if v < 10 else f"{v:.0f} ms", 125, "Time per call at preset M (ms)")
title(ax, "Runtime vs. lower bounds, preset M (53,056 columns)",
      "Moving the data takes 4.8 ms; the FP64 work alone takes 56 ms. Numba on 3 CPU cores: 3,025 ms")
fig.savefig("charts/2_time_vs_bounds.png"); plt.close(fig)

# 3. Where the GPU is busy (ncu, % of peak)
fig, ax = plt.subplots(figsize=(8, 4.2))
hbar(ax, ["FP64 pipeline", "SM compute", "FP64 FLOP rate", "Occupancy (warps)", "Memory", "DRAM bandwidth"],
     [71.3, 71.3, 47, 15.0, 12.3, 11.5], [BLUE] * 6, lambda v: f"{v:.0f}%", 100, "% of peak (Nsight Compute)")
title(ax, "Utilisation of the GPU", "Compute units are busy, memory is mostly idle")
fig.savefig("charts/3_utilisation.png"); plt.close(fig)

# 4. Why warps wait
fig, ax = plt.subplots(figsize=(8, 3.4))
hbar(ax, ["Waiting for a special-function or\nmemory-I/O result (short scoreboard)",
          "Waiting for the previous\nFP64 result (fixed latency)", "Other"],
     [10.8, 8.3, 3.0], [BLUE] * 3, lambda v: f"{v:.1f} cycles", 13, "Cycles per issued instruction, per warp (total 22.1)")
title(ax, "Why warps stall", "Only 7.2 of 48 warps fit on an SM (255 registers each): no one else is ready 91% of the time")
fig.savefig("charts/4_stalls.png"); plt.close(fig)

# 5. Column grouping experiment
fig, ax = plt.subplots(figsize=(8, 3.4))
hbar(ax, ["32 columns, 1 warp (default)", "64 columns, 2 warps", "16 columns, 1 warp"], [101.3, 101.4, 174.2],
     [BLUE] * 3, lambda v: f"{v:.0f} ms", 200, "Time per call at preset M (ms)")
title(ax, "Column grouping per program", "Registers cap the warps per SM, so 32 vs 64 makes no difference; 16 leaves half of each warp idle")
fig.savefig("charts/5_column_grouping.png"); plt.close(fig)

# 6. Memory traffic of the profiled launch
fig, ax = plt.subplots(figsize=(8, 3.0))
hbar(ax, ["Inputs and outputs, each once", "Measured DRAM traffic"], [COMPULSORY / 1e9, DRAM / 1e9], [GRAY, BLUE],
     lambda v: f"{v:.2f} GB", 2.6, "Bytes moved in the profiled launch (GB)")
title(ax, "Memory traffic: 2.6x the minimum",
      "Scratch buffer and register spills add the rest, yet DRAM is only 11.5% busy")
fig.savefig("charts/6_memory_traffic.png"); plt.close(fig)
print("done")
