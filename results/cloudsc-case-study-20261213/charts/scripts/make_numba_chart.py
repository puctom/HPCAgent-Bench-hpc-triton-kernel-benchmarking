"""Slide chart: our Triton kernel vs the benchmark's parallel Numba version on the same data (preset XL)."""
import runpy
from unittest import mock

import matplotlib.pyplot as plt

with mock.patch.object(plt.Figure, "savefig"):          # reuse make_charts' style and helpers, write nothing
    g = runpy.run_path("make_charts.py")
hbar, title, GRAY, BLUE = (g[k] for k in ("hbar", "title", "GRAY", "BLUE"))
NUMBA = 18265.8                                         # ms, results_dinner/monolith_numba_XL.txt (harness median)
T16, TDIV = 638.90, 427.69                              # ms, results_final/stack4.csv (one job): original, optimised

fig, ax = plt.subplots(figsize=(8, 3.4))
hbar(ax, ["Numba, 3 CPU cores", "Triton, original", "Triton, optimised"], [NUMBA, T16, TDIV],
     [GRAY, GRAY, BLUE], lambda v: f"{v:.0f} ms" if v < 1e3 else f"{v / 1e3:.1f} s", 21500,
     "Time per call at preset XL (ms), same inputs")
title(ax, f"Same data: the optimised Triton kernel is {NUMBA / TDIV:.0f}x faster than parallel Numba",
      f"Numba: the benchmark's own nopython-parallel version on the 3 cores of a GPU job; original Triton: "
      f"{NUMBA / T16:.0f}x")
fig.savefig("charts/23_triton_vs_numba.png")
print("wrote charts/23_triton_vs_numba.png", round(NUMBA / TDIV, 1), round(NUMBA / T16, 1))
