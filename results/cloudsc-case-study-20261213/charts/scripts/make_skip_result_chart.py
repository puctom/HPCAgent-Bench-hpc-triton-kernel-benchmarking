"""Slide chart: the skip check on the sink limiter, from one job (run_skip.sh: interleaved, 3 rounds, preset XL)."""
import runpy
from unittest import mock

import matplotlib.pyplot as plt

with mock.patch.object(plt.Figure, "savefig"):          # reuse make_charts' style and helpers, write nothing
    g = runpy.run_path("make_charts.py")
hbar, title, GRAY, BLUE = (g[k] for k in ("hbar", "title", "GRAY", "BLUE"))
CUR, SKIP = 495.16, 427.69                              # ms, results_final/stack4.csv (one job, median of 3 rounds)

fig, ax = plt.subplots(figsize=(8, 2.9))
hbar(ax, ["1 launch + safe division", "+ skip check (sink limiter)"], [CUR, SKIP], [GRAY, BLUE],
     lambda v: f"{v:.0f} ms", 560, "Time per call at preset XL (ms), same job")
title(ax, f"Skip check on the sink limiter: {1 - SKIP / CUR:.1%} faster, bit-identical",
      "Whole warps skip 68% of the limiter's 25 species blocks; registers and spills unchanged")
fig.savefig("charts/24_skip_result.png")
print("wrote charts/24_skip_result.png")
