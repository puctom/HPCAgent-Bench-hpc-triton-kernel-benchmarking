"""Slide figure: why CUDA can skip a conditional block when no column in a warp needs it, and our Triton code can't."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

BLUE, GRAY, IDLE, IDLE_EDGE = "#257de0", "#c9c9c9", "#fbe3d6", "#d9825b"
INK, INK2, BAND = "#191919", "#666666", "#f4f6f9"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.25, "hatch.color": IDLE_EDGE,
})

fig, ax = plt.subplots(figsize=(12, 5.6))
X_COL, X_CUDA, X_TRI, W_BAR = 0.0, 38.0, 70.0, 26.0
ROWS = [  # (label, which of the 32 columns need the block)
    ("All 32 columns need it", np.ones(32, bool)),
    ("Some columns need it", np.array([i % 5 in (0, 2) or 11 <= i <= 15 for i in range(32)])),
    ("No column needs it", np.zeros(32, bool)),
]
Y = [38.0, 24.0, 10.0]
H = 6.0

# headers: what the code looks like
ax.text(X_COL, 52, "One warp = 32 columns", fontsize=14, weight="bold", va="bottom")
ax.text(X_COL, 49.6, "does the column need the block?", fontsize=11.5, color=INK2, va="bottom")
ax.text(X_CUDA, 52, "CUDA", fontsize=14, weight="bold", va="bottom")
ax.text(X_CUDA, 49.6, "if (need) { … }", fontsize=12, family="DejaVu Sans Mono", color=INK2, va="bottom")
ax.text(X_TRI, 52, "Triton (tl.where)", fontsize=14, weight="bold", va="bottom")
ax.text(X_TRI, 49.6, "x = tl.where(need, new, x)", fontsize=12, family="DejaVu Sans Mono", color=INK2,
        va="bottom")

for k, ((label, need), y) in enumerate(zip(ROWS, Y)):
    if k == 2:  # the row that makes the difference
        ax.add_patch(Rectangle((-1.5, y - 4.2), 100.5, H + 7.2, color=BAND, lw=0, zorder=0))
    ax.text(X_COL, y + H + 0.9, label, fontsize=12.5, va="bottom")
    for i, n in enumerate(need):
        ax.add_patch(Rectangle((X_COL + i * 0.95, y + 1.0), 0.8, H - 2.0, color=BLUE if n else GRAY, lw=0))

    # CUDA
    if k == 2:
        ax.add_patch(FancyBboxPatch((X_CUDA, y), W_BAR, H, boxstyle="round,pad=0,rounding_size=0.6",
                                    fill=False, edgecolor=INK2, lw=1.0, ls=(0, (4, 3))))
        ax.text(X_CUDA + W_BAR / 2, y + H / 2, "skipped: 0 work", ha="center", va="center", fontsize=12.5,
                weight="bold")
    else:
        ax.add_patch(FancyBboxPatch((X_CUDA, y), W_BAR, H, boxstyle="round,pad=0,rounding_size=0.6",
                                    color=BLUE, lw=0))
        ax.text(X_CUDA + W_BAR / 2, y + H / 2, "block runs once", ha="center", va="center", fontsize=12.5,
                color="white", weight="bold")

    # Triton: always runs; results for columns that didn't need it are thrown away
    if k == 2:
        ax.add_patch(FancyBboxPatch((X_TRI, y), W_BAR, H, boxstyle="round,pad=0,rounding_size=0.6",
                                    facecolor=IDLE, edgecolor=IDLE_EDGE, lw=1.0))
        ax.text(X_TRI + W_BAR / 2, y + H / 2, "runs anyway,\nall results discarded", ha="center", va="center",
                fontsize=12, weight="bold", color="#7a3412")
    else:
        ax.add_patch(FancyBboxPatch((X_TRI, y), W_BAR, H, boxstyle="round,pad=0,rounding_size=0.6",
                                    color=BLUE, lw=0))
        ax.text(X_TRI + W_BAR / 2, y + H / 2, "block runs once", ha="center", va="center", fontsize=12.5,
                color="white", weight="bold")

ax.text(X_CUDA + W_BAR / 2, Y[1] - 1.0, "unused threads masked off", ha="center", va="top",
        fontsize=10.5, color=INK2)
ax.text(X_TRI + W_BAR / 2, Y[1] - 1.0, "unused results discarded", ha="center", va="top",
        fontsize=10.5, color=INK2)

# why
ax.text(X_COL, 1.2, "Why: in Triton a program works on all 32 columns as one vector, and an  if  needs one value for "
        "the whole program,", fontsize=12, va="bottom")
ax.text(X_COL, -1.6, "not one per column. So a per-column condition becomes tl.where, and the block is always "
        "computed.", fontsize=12, va="bottom")

ax.set_xlim(-2, 99)
ax.set_ylim(-3, 56)
ax.axis("off")
fig.savefig("charts/19_why_no_skip.png")
print("wrote charts/19_why_no_skip.png")
