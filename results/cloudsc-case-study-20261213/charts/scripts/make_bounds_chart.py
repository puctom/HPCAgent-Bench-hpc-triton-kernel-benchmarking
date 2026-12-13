"""Slide chart 9, with the one-job numbers of run_stack.sh: the three versions against the two lower bounds (XL)."""
import runpy
import sys
from unittest import mock

import matplotlib.pyplot as plt

with mock.patch.object(plt.Figure, "savefig"):          # reuse make_charts' constants and helpers, write nothing
    g = runpy.run_path("make_charts.py")
T_MEM, T_FP64, hbar, title, GRAY, BLUE = (g[k] for k in ("T_MEM", "T_FP64", "hbar", "title", "GRAY", "BLUE"))
T16, T1, TDIV, TSKIP = 638.90, 527.09, 495.16, 427.69   # ms, results_final/stack4.csv (median of 3 rounds)

fig, ax = plt.subplots(figsize=(8, 4.6))
hbar(ax, ["Memory lower bound", "FP64 lower bound", "+ skip check", "+ safe division", "1 launch", "16 launches (original)"],
     [T_MEM, T_FP64, TSKIP, TDIV, T1, T16], [GRAY, GRAY, BLUE, GRAY, GRAY, GRAY], lambda v: f"{v:.0f} ms", 760,
     "Time per call at preset XL (ms)")
title(ax, "Runtime vs. lower bounds, preset XL (318,400 columns)",
      f"From {T16 / T_FP64:.2f}x to {TSKIP / T_FP64:.2f}x the FP64 bound (FP64 at the rated 2.57 GHz)")
fig.savefig("charts/9_xl_vs_bounds.png")
print("wrote charts/9_xl_vs_bounds.png", round(T16 / T_FP64, 2), round(TSKIP / T_FP64, 2))
