"""Slide figure: the remedy, a warp-wide check that lets our Triton code skip a block when no column needs it."""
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
ax.text(X_COL, 55, "One warp = 32 columns", fontsize=14, weight="bold", va="bottom")
ax.text(X_COL, 54.4, "does the column need the block?", fontsize=11.5, color=INK2, va="top")
ax.text(X_CUDA, 55, "Triton, current", fontsize=14, weight="bold", va="bottom")
ax.text(X_CUDA, 54.4, "x = tl.where(need, new, x)", fontsize=12, family="DejaVu Sans Mono", color=INK2, va="top")
ax.text(X_TRI, 55, "With a skip check", fontsize=14, weight="bold", va="bottom")
ax.text(X_TRI, 54.4, "if tl.max(need) > 0:\n    x = tl.where(need, new, x)", fontsize=12, family="DejaVu Sans Mono",
        color=INK2, va="top", linespacing=1.25)

for k, ((label, need), y) in enumerate(zip(ROWS, Y)):
    if k == 2:  # the row that makes the difference
        ax.add_patch(Rectangle((-1.5, y - 4.2), 100.5, H + 7.2, color=BAND, lw=0, zorder=0))
    ax.text(X_COL, y + H + 0.9, label, fontsize=12.5, va="bottom")
    for i, n in enumerate(need):
        ax.add_patch(Rectangle((X_COL + i * 0.95, y + 1.0), 0.8, H - 2.0, color=BLUE if n else GRAY, lw=0))

    # our Triton now: always runs
    if k == 2:
        ax.add_patch(FancyBboxPatch((X_CUDA, y), W_BAR, H, boxstyle="round,pad=0,rounding_size=0.6",
                                    facecolor=IDLE, edgecolor=IDLE_EDGE, lw=1.0))
        ax.text(X_CUDA + W_BAR / 2, y + H / 2, "runs anyway,\nall results discarded", ha="center", va="center",
                fontsize=12, weight="bold", color="#7a3412")
    else:
        ax.add_patch(FancyBboxPatch((X_CUDA, y), W_BAR, H, boxstyle="round,pad=0,rounding_size=0.6",
                                    color=BLUE, lw=0))
        ax.text(X_CUDA + W_BAR / 2, y + H / 2, "block runs once", ha="center", va="center", fontsize=12.5,
                color="white", weight="bold")

    # with the check: skipped when no column needs it
    if k == 2:
        ax.add_patch(FancyBboxPatch((X_TRI, y), W_BAR, H, boxstyle="round,pad=0,rounding_size=0.6",
                                    fill=False, edgecolor=INK2, lw=1.0, ls=(0, (4, 3))))
        ax.text(X_TRI + W_BAR / 2, y + H / 2, "skipped", ha="center", va="center", fontsize=12.5,
                weight="bold")
    else:
        ax.add_patch(FancyBboxPatch((X_TRI, y), W_BAR, H, boxstyle="round,pad=0,rounding_size=0.6",
                                    color=BLUE, lw=0))
        ax.text(X_TRI + W_BAR / 2, y + H / 2, "block runs once", ha="center", va="center", fontsize=12.5,
                color="white", weight="bold")

ax.text(X_CUDA + W_BAR / 2, Y[1] - 1.0, "unused results discarded", ha="center", va="top",
        fontsize=10.5, color=INK2)
ax.text(X_TRI + W_BAR / 2, Y[1] - 1.0, "same as current", ha="center", va="top",
        fontsize=10.5, color=INK2)

# why
ax.text(X_TRI + W_BAR / 2, Y[2] - 1.0, "cost: one 32-column check", ha="center", va="top", fontsize=10.5, color=INK2)
ax.text(X_COL, 1.2, "Why it works: \"does any column need it?\" is one value for the whole program, so Triton can "
        "branch on it. One program is one", fontsize=12, va="bottom")
ax.text(X_COL, -1.6, "warp here, so it skips exactly when CUDA would. Applied to the sink limiter: bit-identical, "
        "13.6% faster at XL.", fontsize=12, va="bottom")

ax.set_xlim(-2, 99)
ax.set_ylim(-3, 59)
ax.axis("off")
fig.savefig("charts/20_skip_remedy.png")
print("wrote charts/20_skip_remedy.png")
