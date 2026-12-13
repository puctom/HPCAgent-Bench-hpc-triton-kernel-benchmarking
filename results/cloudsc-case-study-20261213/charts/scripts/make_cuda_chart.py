"""Slide chart 15, updated: Triton vs ECMWF's CUDA per column and level (Nsight Compute, clock locked at 2.57 GHz).

The optimised Triton bar is an estimate until profiled: the profiled 1-launch time per cell times the two measured
same-job speedups (safe division: results/stack.csv, skip check: results_skip/timing.csv). Pass a measured value
(ns per cell from compare_profiles.py) as the first argument to replace it.
"""
import runpy
import sys
from unittest import mock

import matplotlib.pyplot as plt

with mock.patch.object(plt.Figure, "savefig"):          # reuse make_charts' style and helpers, write nothing
    g = runpy.run_path("make_charts.py")
hbar, title, GRAY, BLUE = (g[k] for k in ("hbar", "title", "GRAY", "BLUE"))
TRI1, CUDA, CUDA_K = 22.67, 17.47, 16.04                # ns per column-level, profiled (compare_profiles.py)
measured = len(sys.argv) > 1
OPT = float(sys.argv[1]) if measured else TRI1 * (427.69 / 527.09)   # results_final/stack4.csv, one job

fig, ax = plt.subplots(figsize=(8, 3.9))
bars = hbar(ax, ["Triton, 1 launch", f"Triton, optimised{'' if measured else ' (estimate)'}", "ECMWF CUDA, plain",
                 "ECMWF CUDA, k-caching"], [TRI1, OPT, CUDA, CUDA_K], [GRAY, BLUE, GRAY, GRAY],
            lambda v: f"{v:.1f} ns", 27, "Kernel time per column and level (ns), same GPU and clock")
if not measured:
    for p in ax.patches:
        if abs(p.get_width() - OPT) < 1e-9:
            p.set_hatch("//"); p.set_edgecolor("white"); p.set_linewidth(0)
title(ax, f"Optimised Triton: within {OPT / CUDA - 1:.0%} of ECMWF's plain CUDA per cell"
          f"{'' if measured else ' (estimate)'}",
      "Different inputs: synthetic, 76 levels (Triton) vs. ECMWF's real data, 123 levels (CUDA)"
      + ("" if measured else "\nEstimate = profiled 1-launch time x the measured speedups of safe division and skip check"))
fig.savefig("charts/15_triton_vs_cuda.png")
print("wrote charts/15_triton_vs_cuda.png", round(OPT, 2), round(OPT / CUDA, 3), round(OPT / CUDA_K, 3))
