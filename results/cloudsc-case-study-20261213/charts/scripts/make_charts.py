"""Slide charts for the CloudSC monolith Triton study, RTX 5060 Ti, preset XL (318,400 columns).

Times are wall-clock at XL. Profile numbers: "old" = one 311-block launch of the 16-launch version (Nsight Compute, M,
the launch XL repeats 16 times); "new" = the whole XL call of the persistent kernel. Nsight Compute locks the SM clock
at the rated 2.57 GHz; unprofiled runs boost about 10% higher. Chart 5 is still the M run.
"""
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
PEAK_FP64, PEAK_BW = 370.0, 448.0            # GFLOP/s, GB/s
T_LAUNCH = 41.42e-3                          # s, profiled launch
DFMA, DOTHER = 92_124_695, 59_277_574        # warp-level FP64 instructions in that launch
COLS_LAUNCH, COLS_XL = 19_904, 318_400
FLOP_COL = (2 * DFMA + DOTHER) * 32 / COLS_LAUNCH        # FP64 FLOP per column
DRAM_COL = 50.76e9 * T_LAUNCH / COLS_LAUNCH              # DRAM bytes per column
MIN_COL = 40_464                                         # every array read or written once, per column
FLOP_XL = FLOP_COL * COLS_XL
T_OLD, T_4L, T_PERS = 602.25, 519.22, 495.92             # ms at XL: 16 launches, 4 launches, persistent
T_MEM = COLS_XL * MIN_COL / (PEAK_BW * 1e9) * 1e3
T_FP64 = FLOP_XL / (PEAK_FP64 * 1e9) * 1e3
AI = FLOP_COL / DRAM_COL
G_OLD, G_PERS = FLOP_XL / T_OLD / 1e6, FLOP_XL / T_PERS / 1e6
# persistent kernel, whole XL call, profiled (clock locked at 2.57 GHz)
T_PROF_NEW = 548.585e-3                      # s
DRAM_NEW = 62.058615e9 * T_PROF_NEW          # bytes
G_PROF_OLD = FLOP_COL * COLS_LAUNCH / T_LAUNCH / 1e9
G_PROF_NEW = FLOP_XL / T_PROF_NEW / 1e9
AI_NEW = FLOP_XL / DRAM_NEW
NUMBA_XL = 18_368.2                          # ms, 3 CPU cores
print(f"XL: {FLOP_XL/1e9:.1f} GFLOP, AI {AI:.2f}, bounds {T_MEM:.1f} / {T_FP64:.0f} ms, "
      f"{G_OLD:.0f} / {G_PERS:.0f} GFLOP/s, traffic {DRAM_COL*COLS_XL/1e9:.1f} vs {MIN_COL*COLS_XL/1e9:.1f} GB")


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


# 1. Roofline at XL
fig, ax = plt.subplots(figsize=(8, 4.8))
x = np.logspace(-1, 2, 400)
ax.plot(x, np.minimum(PEAK_FP64, PEAK_BW * x), color=INK2, linewidth=2, zorder=2)
ridge = PEAK_FP64 / PEAK_BW
ax.axvline(ridge, color=AXIS, linestyle=(0, (3, 3)), linewidth=1, zorder=1)
ax.scatter([AI], [G_PROF_OLD], s=90, color=GRAY, zorder=4, edgecolors="white", linewidths=2)
ax.scatter([AI_NEW], [G_PROF_NEW], s=90, color=BLUE, zorder=5, edgecolors="white", linewidths=2)
ax.annotate(f"1 launch (persistent): {G_PROF_NEW:.0f} GFLOP/s", (AI_NEW, G_PROF_NEW), xytext=(14, 4),
            textcoords="offset points", fontsize=12, color=INK)
ax.annotate(f"16 launches: {G_PROF_OLD:.0f} GFLOP/s", (AI, G_PROF_OLD), xytext=(14, -22),
            textcoords="offset points", fontsize=12, color=INK2)
ax.text(30, PEAK_FP64 * 1.12, f"FP64 peak {PEAK_FP64:.0f} GFLOP/s", fontsize=12, color=INK2, ha="center")
ax.text(0.2, 30, f"memory bandwidth\n{PEAK_BW:.0f} GB/s", fontsize=12, color=INK2)
ax.text(ridge * 1.08, 12, f"ridge {ridge:.2f}", fontsize=11, color=INK2)
ax.text(0.02, 0.97, "Nsight Compute, clock locked at the rated 2.57 GHz", transform=ax.transAxes,
        fontsize=10, color=INK2, ha="left", va="top")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.1, 100); ax.set_ylim(10, 800)
ax.set_xlabel("Arithmetic intensity (FP64 FLOP per DRAM byte)")
ax.set_ylabel("Performance (GFLOP/s)")
ax.grid(which="major", color=GRID, linewidth=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
title(ax, "FP64 roofline, RTX 5060 Ti, preset XL",
      f"Compute-bound: {G_PROF_OLD / PEAK_FP64:.0%} of FP64 peak with 16 launches, {G_PROF_NEW / PEAK_FP64:.0%} with one")
fig.savefig("charts/1_roofline.png"); plt.close(fig)

# 2. XL against the two lower bounds (16-launch version)
fig, ax = plt.subplots(figsize=(8, 3.6))
hbar(ax, ["Memory lower bound", "FP64 lower bound", "Triton, 16 launches"], [T_MEM, T_FP64, T_OLD],
     [GRAY, GRAY, BLUE], lambda v: f"{v:.0f} ms", 700, "Time per call at preset XL (ms)")
title(ax, "Runtime vs. lower bounds, preset XL (318,400 columns)",
      f"Data alone: {T_MEM:.0f} ms. FP64 alone: {T_FP64:.0f} ms. Numba on 3 CPU cores: {NUMBA_XL / 1e3:.1f} s")
fig.savefig("charts/2_time_vs_bounds.png"); plt.close(fig)

# 3. Where the GPU is busy (ncu, % of peak): old launch vs persistent XL
fig, ax = plt.subplots(figsize=(8, 4.4))
cats = ["FP64 pipeline", "FP64 FLOP rate", "Occupancy (warps)", "Memory", "DRAM bandwidth"]
old = [71.3, 100 * G_PROF_OLD / PEAK_FP64, 15.0, 12.3, 11.5]
new = [86.0, 100 * G_PROF_NEW / PEAK_FP64, 16.5, 18.0, 14.1]
y = np.arange(len(cats))[::-1]
h = 0.36
ax.barh(y + h / 2 + 0.01, old, height=h, color=GRAY, zorder=3, label="16 launches")
ax.barh(y - h / 2 - 0.01, new, height=h, color=BLUE, zorder=3, label="1 launch (persistent)")
for yi, a, b in zip(y, old, new):
    ax.text(a + 1.2, yi + h / 2 + 0.01, f"{a:.0f}%", va="center", fontsize=12, color=INK2)
    ax.text(b + 1.2, yi - h / 2 - 0.01, f"{b:.0f}%", va="center", fontsize=12, color=INK)
ax.set_yticks(y, cats, fontsize=13, color=INK)
ax.set_xlim(0, 100); ax.set_xlabel("% of peak (Nsight Compute)")
ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0); ax.tick_params(axis="y", length=0)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=12)
title(ax, "Utilisation of the GPU", "One launch keeps the FP64 unit busier (86%); memory stays mostly idle")
fig.savefig("charts/3_utilisation.png"); plt.close(fig)

# 4. Why warps wait (persistent, XL): cycles between two instructions of a warp, by stall reason
fig, ax = plt.subplots(figsize=(8, 4.2))
hbar(ax, ["Waiting for a slow result,\nmostly FP64 (short scoreboard)", "Compiler NOPs between\nFP64 instructions (wait)",
          "Issuing the instruction", "Memory, incl. spills\n(long scoreboard)", "Instruction cache miss", "Other"],
     [11.40, 8.33, 1.00, 0.56, 0.56, 0.30], [BLUE, BLUE, GRAY, GRAY, GRAY, GRAY], lambda v: f"{v:.1f} cycles", 13.5,
     "Cycles per issued instruction, per warp (total 22.2)")
title(ax, "Why warps stall: almost all of it is FP64 latency",
      "8 warps per SM (255 registers each) are too few to hide it: 91% of the time no warp is ready")
fig.savefig("charts/4_stalls.png"); plt.close(fig)

# 6. Memory traffic per XL call (persistent kernel, measured)
fig, ax = plt.subplots(figsize=(8, 3.0))
hbar(ax, ["Inputs and outputs, each once", "Measured DRAM traffic"], [MIN_COL * COLS_XL / 1e9, DRAM_NEW / 1e9],
     [GRAY, BLUE], lambda v: f"{v:.1f} GB", 40, "GB moved per call at preset XL (Nsight Compute)")
title(ax, f"Memory traffic: {DRAM_NEW / (MIN_COL * COLS_XL):.1f}x the minimum",
      "Scratch buffer and register spills add the rest, yet DRAM is only 14% busy")
fig.savefig("charts/6_memory_traffic.png"); plt.close(fig)

# 7. Launch strategy
fig, ax = plt.subplots(figsize=(8, 3.4))
hbar(ax, ["16 launches (512 MiB scratch)", "4 launches (2 GiB scratch)", "1 launch, persistent (237 MiB)"],
     [T_OLD, T_4L, T_PERS], [GRAY, GRAY, BLUE], lambda v: f"{v:.0f} ms", 700, "Time per call at preset XL (ms)")
title(ax, f"One launch instead of 16: {1 - T_PERS / T_OLD:.0%} less time",
      "Every launch ends with a partly idle GPU; the persistent kernel has that tail only once")
fig.savefig("charts/7_launch_strategy.png"); plt.close(fig)

# 8. Programs per SM in the persistent kernel
fig, ax = plt.subplots(figsize=(8, 3.4))
hbar(ax, ["4 per SM (half of what fits)", "8 per SM (all that fit)", "16 per SM (twice what fits)"],
     [583.0, T_PERS, 495.1], [GRAY, BLUE, GRAY], lambda v: f"{v:.0f} ms", 700, "Time per call at preset XL (ms)")
title(ax, "Warps per SM still matter",
      "Half the warps costs 18%: a waiting warp needs others to switch to. Extra programs cost nothing")
fig.savefig("charts/8_programs_per_sm.png"); plt.close(fig)

# 9. Result against the lower bounds
fig, ax = plt.subplots(figsize=(8, 3.8))
hbar(ax, ["Memory lower bound", "FP64 lower bound", "Triton, persistent", "Triton, 16 launches"],
     [T_MEM, T_FP64, T_PERS, T_OLD], [GRAY, GRAY, BLUE, GRAY], lambda v: f"{v:.0f} ms", 700,
     "Time per call at preset XL (ms)")
title(ax, "Runtime vs. lower bounds, preset XL (318,400 columns)",
      f"Now {T_PERS / T_FP64:.2f}x the FP64 bound at the rated clock (was {T_OLD / T_FP64:.2f}x)")
fig.savefig("charts/9_xl_vs_bounds.png"); plt.close(fig)
# 10. Where the time goes (stall samples by kernel section, persistent, XL)
import csv
rows = sorted(csv.DictReader(open("results/sections_xl.csv")), key=lambda r: -float(r["time_pct"]))
top, rest = rows[:11], rows[11:]
names = [r["section"] for r in top] + [f"{len(rest)} other sections"]
vals = [float(r["time_pct"]) for r in top] + [sum(float(r["time_pct"]) for r in rest)]
hot = {"Sink limiter", "FP64 division slow path", "Rain evaporation"}
fig, ax = plt.subplots(figsize=(8, 5.6))
hbar(ax, names, vals, [BLUE if n in hot else GRAY for n in names], lambda v: f"{v:.0f}%", 26,
     "% of warp time (Nsight Compute stall sampling, XL)")
title(ax, "Where the time goes", "Blue: the limiter (registers), the division slow path (fixable) and rain evaporation")
fig.savefig("charts/10_time_by_section.png"); plt.close(fig)

# 11. Instruction mix (persistent, XL)
mix = [("NOPs the compiler inserts", 53.9), ("FP64 arithmetic", 15.8), ("Integer, FP32, other", 11.0),
       ("Register moves", 9.7), ("Selects (tl.where)", 5.2), ("Branches and calls", 3.5), ("Loads and stores", 0.9)]
fig, ax = plt.subplots(figsize=(8, 4.2))
hbar(ax, [m[0] for m in mix], [m[1] for m in mix], [BLUE, BLUE] + [GRAY] * 5, lambda v: f"{v:.0f}%" if v >= 1 else f"{v:.1f}%",
     65, "% of executed warp instructions (XL)")
title(ax, "What the GPU executes", "Over half are NOPs padding dependent FP64 instructions; real FP64 math is 16%")
fig.savefig("charts/11_instruction_mix.png"); plt.close(fig)
# 12. Register cap (persistent, XL)
fig, ax = plt.subplots(figsize=(8, 3.4))
hbar(ax, ["255 registers: 8 warps per SM, 38 B spilled", "Cap 168: 12 warps per SM, 130 B spilled",
          "Cap 128: 16 warps per SM, 178 B spilled"], [495.4, 498.8, 497.4], [BLUE, GRAY, GRAY],
     lambda v: f"{v:.0f} ms", 700, "Time per call at preset XL (ms)")
title(ax, "Capping registers no longer helps",
      "More warps fit, but the FP64 unit is already 86% busy, and the extra spills cancel the rest")
fig.savefig("charts/12_register_cap.png"); plt.close(fig)

# 13. Same kernel in FP32 (persistent, XL)
T_FP32 = 54.40
fig, ax = plt.subplots(figsize=(8, 3.0))
hbar(ax, ["FP64 (the benchmark)", "FP32 (experiment)"], [T_PERS, T_FP32], [GRAY, BLUE], lambda v: f"{v:.0f} ms", 700,
     "Time per call at preset XL (ms)")
title(ax, f"The same Triton kernel in FP32 is {T_PERS / T_FP32:.0f}x faster",
      "This GPU does FP64 at 1/64 of its FP32 speed: most of the FP64 time is the hardware")
fig.savefig("charts/13_fp32_time.png"); plt.close(fig)

# 14. What limits each precision (Nsight Compute, XL)
fig, ax = plt.subplots(figsize=(8, 3.4))
cats = ["Compute (SM) throughput", "DRAM bandwidth"]
f64v, f32v = [86.0, 14.1], [15.3, 67.5]
y = np.arange(len(cats))[::-1]
h = 0.36
ax.barh(y + h / 2 + 0.01, f64v, height=h, color=GRAY, zorder=3, label="FP64")
ax.barh(y - h / 2 - 0.01, f32v, height=h, color=BLUE, zorder=3, label="FP32")
for yi, a, b in zip(y, f64v, f32v):
    ax.text(a + 1.2, yi + h / 2 + 0.01, f"{a:.0f}%", va="center", fontsize=12, color=INK2)
    ax.text(b + 1.2, yi - h / 2 - 0.01, f"{b:.0f}%", va="center", fontsize=12, color=INK)
ax.set_yticks(y, cats, fontsize=13, color=INK)
ax.set_xlim(0, 100); ax.set_xlabel("% of peak (Nsight Compute, XL)")
ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0); ax.tick_params(axis="y", length=0)
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.legend(loc="lower right", frameon=False, fontsize=12)
title(ax, "In FP32 the limit moves to memory",
      "Warps then wait on memory 13 of every 16 cycles; traffic is 2.6x the minimum (the scratch buffer)")
fig.savefig("charts/14_fp32_limits.png"); plt.close(fig)
# 5 (XL). Column grouping in the persistent kernel (same job)
fig, ax = plt.subplots(figsize=(8, 3.4))
hbar(ax, ["32 columns per program, 1 warp", "64 columns per program, 2 warps", "16 columns per program, 1 warp"],
     [526.7, 528.3, 1043.5], [BLUE, GRAY, GRAY], lambda v: f"{v:.0f} ms", 1250, "Time per call at preset XL (ms)")
title(ax, "Column grouping: 32 per warp is already the best",
      "64 runs the same warps in pairs; 16 leaves half of every warp idle, so it takes twice as long")
fig.savefig("charts/5_column_grouping.png"); plt.close(fig)

# 15. Triton vs ECMWF's CUDA, per column and level (Nsight Compute, clock locked at 2.57 GHz)
fig, ax = plt.subplots(figsize=(8, 3.4))
hbar(ax, ["Triton, 1 launch", "ECMWF CUDA, plain", "ECMWF CUDA, k-caching"], [22.67, 17.47, 16.04], [BLUE, GRAY, GRAY],
     lambda v: f"{v:.1f} ns", 27, "Kernel time per column and level (ns), same GPU and clock")
title(ax, "ECMWF's hand-written CUDA is 1.4x faster per cell",
      "Different inputs: synthetic, 76 levels (Triton) vs. ECMWF's real data, 123 levels (CUDA)")
fig.savefig("charts/15_triton_vs_cuda.png"); plt.close(fig)

# 16. Why: FP64 instructions per cell
fig, ax = plt.subplots(figsize=(8, 3.4))
hbar(ax, ["Triton, 1 launch", "ECMWF CUDA, plain", "ECMWF CUDA, k-caching"], [3608, 2648, 2513], [BLUE, GRAY, GRAY],
     lambda v: f"{v:,.0f}", 4300, "FP64 warp instructions per warp and level")
title(ax, "Triton runs 44% more FP64 instructions per cell",
      "Both keep the FP64 unit ~85% busy, so the time gap (1.41x) follows the instruction count (1.44x)")
fig.savefig("charts/16_fp64_per_cell.png"); plt.close(fig)

# 17. Safe division (persistent, XL, same job)
fig, ax = plt.subplots(figsize=(8, 3.4))
hbar(ax, ["Baseline (1 launch)", "Safe division, 33 hot sites", "Safe division, all 138 sites"], [526.6, 494.3, 482.0],
     [GRAY, BLUE, GRAY], lambda v: f"{v:.0f} ms", 650, "Time per call at preset XL (ms), same job")
title(ax, "Avoiding the division slow path: 6% faster, bit-identical",
      "All sites: 8.5% faster but a 10-minute compile and last-bit differences; 33 hot sites: same output, 3-minute compile")
fig.savefig("charts/17_safe_division.png"); plt.close(fig)
print("done")
