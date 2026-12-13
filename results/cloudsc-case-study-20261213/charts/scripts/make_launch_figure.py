"""Slide figure: why one persistent launch is faster than 16 launches (slot occupancy over time, preset XL)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BLUE, IDLE, IDLE_EDGE = "#257de0", "#fbe3d6", "#d9825b"
INK, INK2, AXIS = "#191919", "#666666", "#c2c2c2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.25, "hatch.color": IDLE_EDGE,
})

SLOTS = 288
T_OLD, T_NEW = 638.90, 527.09                       # ms, results_final/stack4.csv (one job, median of 3 rounds)
TAIL = (T_OLD - T_NEW) / (16 - 1)                   # ms per tail: 15 tails removed
N_LAUNCH = 16
TAIL_OLD = 46 / SLOTS                               # 3rd round of a 622-program launch: 46 of 288 slots busy
TAIL_NEW = 158 / SLOTS                              # last round of the persistent kernel: 158 of 288 busy
H, GAP = 1.0, 0.55                                  # row height, gap between rows
GAPW = 1.6                                          # ms of white space drawn between launches

fig, ax = plt.subplots(figsize=(11, 4.4))


def row(y, segments):
    """Draw one timeline: segments of (start, length, busy fraction); the empty part of a tail is hatched."""
    for start, length, frac in segments:
        ax.add_patch(Rectangle((start, y), length, H * frac, color=BLUE, lw=0))
        if frac < 1:
            ax.add_patch(Rectangle((start, y + H * frac), length, H * (1 - frac), facecolor=IDLE,
                                   edgecolor=IDLE_EDGE, hatch="////", lw=0.6))


# before: 16 launches, each = full slots, then a tail where most slots wait for the last programs
y_old = H + GAP
per = T_OLD / N_LAUNCH
segs = []
for i in range(N_LAUNCH):
    s = i * per
    segs += [(s, per - TAIL - GAPW, 1.0), (s + per - TAIL - GAPW, TAIL, TAIL_OLD)]   # white gap = launch boundary
row(y_old, segs)

# after: one launch, full until the work runs out, one tail
row(0, [(0, T_NEW - TAIL, 1.0), (T_NEW - TAIL, TAIL, TAIL_NEW)])

# labels
ax.text(0, y_old + H + 0.14, f"Before: 16 launches, {T_OLD:.0f} ms", fontsize=14, color=INK, va="bottom", weight="bold")
ax.text(0, H + 0.14, f"After: 1 persistent launch, {T_NEW:.0f} ms", fontsize=14, color=INK, va="bottom", weight="bold")
ax.text(T_OLD + 8, y_old + H / 2, f"16 tails\n≈ {16 * TAIL:.0f} ms idle", fontsize=12, color=INK2, va="center")
ax.text(T_NEW + 8, H * 0.75, "1 tail", fontsize=12, color=INK2, va="center")

# saving
ax.plot([T_OLD, T_OLD], [-0.06, H + 0.06], color=INK2, lw=0.9, ls=(0, (3, 3)))
ax.annotate("", xy=(T_NEW + 2, H * 0.3), xytext=(T_OLD - 1, H * 0.3),
            arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
ax.text(T_OLD + 8, H * 0.3, f"−{T_OLD - T_NEW:.0f} ms\n(−{1 - T_NEW / T_OLD:.0%})", fontsize=12.5, color=INK, ha="left", va="center", weight="bold")

# callout on one tail of the old version
k = 8
tx = k * per + per - GAPW - TAIL / 2
ax.annotate("Tail: the launch waits for its last programs,\n242 of 288 slots idle. The next launch can't start yet.",
            xy=(tx, y_old + H + 0.03), xytext=(tx - 12, y_old + H + 0.75), fontsize=11.5, color=INK2,
            ha="left", va="bottom", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))

# legend
lx, ly = 0, -0.42
ax.add_patch(Rectangle((lx, ly - 0.12), 12, 0.2, color=BLUE, lw=0))
ax.text(lx + 17, ly - 0.02, "busy slots", fontsize=11.5, color=INK2, va="center")
ax.add_patch(Rectangle((lx + 120, ly - 0.12), 12, 0.2, facecolor=IDLE, edgecolor=IDLE_EDGE, hatch="////", lw=0.6))
ax.text(lx + 137, ly - 0.02, "idle slots", fontsize=11.5, color=INK2, va="center")
ax.text(lx + 240, ly - 0.02, "height = slots in use (288 = full GPU), width = time", fontsize=11.5, color=INK2,
        va="center")

ax.set_xlim(-5, T_OLD + 95)
ax.set_ylim(-0.6, y_old + H + 1.35)
ax.axis("off")
fig.savefig("charts/18_launch_tails.png")
print("wrote charts/18_launch_tails.png")
