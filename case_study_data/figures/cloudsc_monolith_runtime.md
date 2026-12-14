| label | group | ms (95% CI) | Triton chunked ms (95% CI) | speedup (interval) |
|---|---|---:|---:|---:|
| chunked |  | 624.963 (623.129–628.303) | 624.963 (623.129–628.303) | 1.00 (0.99–1.01) |
| persistent |  | 514.774 (514.452–515.101) | 624.963 (623.129–628.303) | 1.21 (1.21–1.22) |
| safediv |  | 483.764 (483.439–484.225) | 624.963 (623.129–628.303) | 1.29 (1.29–1.30) |
| skip |  | 418.015 (417.607–418.688) | 624.963 (623.129–628.303) | 1.50 (1.49–1.50) |
| sharedlog |  | 398.108 (397.929–398.889) | 624.963 (623.129–628.303) | 1.57 (1.56–1.58) |

Median of all timed calls (3 jobs x 10 for every version and cuSPARSE; Numba: repeat 1, 20 calls). Interval: envelope of the per-job 95% CIs of the median; speedup interval = baseline_lo / ms_hi .. baseline_hi / ms_lo.

### Time breakdown (ms of the median call; rough, from the Nsight Compute capture)

| label | microphysics kernel |
|---|---:|
| chunked | 624.96 |
| persistent | 514.77 |
| safediv | 483.76 |
| skip | 418.01 |
| sharedlog | 398.11 |

GPU groups: profiled GPU time per kernel name (GROUPS in make_plots.py), as shares of the median call. Host / launch gaps = median call time - profiled GPU time, floored at 0. The profiler locks the clocks, so this is a rough split, not a timing.
