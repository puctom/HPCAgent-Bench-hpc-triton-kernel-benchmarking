| label | group | ms (95% CI) | Triton level launches ms (95% CI) | speedup (interval) |
|---|---|---:|---:|---:|
| level launches |  | 257.173 (233.139–263.491) | 257.173 (233.139–263.491) | 1.00 (0.88–1.13) |
| GPU levels |  | 142.964 (137.406–151.689) | 257.173 (233.139–263.491) | 1.80 (1.54–1.92) |
| sync-free |  | 19.783 (19.739–19.929) | 257.173 (233.139–263.491) | 13.00 (11.70–13.35) |
| row blocks |  | 31.646 (31.257–31.925) | 257.173 (233.139–263.491) | 8.13 (7.30–8.43) |
| NaN marker |  | 16.292 (16.250–16.381) | 257.173 (233.139–263.491) | 15.79 (14.23–16.21) |
| vector rows |  | 5.497 (5.454–5.558) | 257.173 (233.139–263.491) | 46.78 (41.95–48.31) |
| grid barrier |  | 11.368 (11.328–11.594) | 257.173 (233.139–263.491) | 22.62 (20.11–23.26) |
| row tiles |  | 9.444 (9.363–9.603) | 257.173 (233.139–263.491) | 27.23 (24.28–28.14) |
| Numba, 48-core CPU |  | 80.672 (80.387–81.730) | 257.173 (233.139–263.491) | 3.19 (2.85–3.28) |
| cuSPARSE SpSV (analysis once) |  | 11.506 (11.484–11.530) | 257.173 (233.139–263.491) | 22.35 (20.22–22.95) |
| cuSPARSE SpSM (with analysis) |  | 33.191 (33.143–33.611) | 257.173 (233.139–263.491) | 7.75 (6.94–7.95) |

Median of all timed calls (3 jobs x 10 for every version and cuSPARSE; Numba: repeat 1, 20 calls). Interval: envelope of the per-job 95% CIs of the median; speedup interval = baseline_lo / ms_hi .. baseline_hi / ms_lo.

### Time breakdown (ms of the median call; rough, from the Nsight Compute capture)

| label | solve kernel | other GPU | host / launch gaps |
|---|---:|---:|---:|
| level launches | 45.39 | 0.00 | 211.78 |
| GPU levels | 45.39 | 0.05 | 97.52 |
| sync-free | 19.78 | 0.01 | 0.00 |
| row blocks | 31.64 | 0.00 | 0.00 |
| NaN marker | 16.28 | 0.01 | 0.00 |
| vector rows | 5.42 | 0.01 | 0.07 |
| grid barrier | 11.37 | 0.00 | 0.00 |
| row tiles | 8.25 | 0.23 | 0.96 |
| Numba, 48-core CPU | - | - | - |
| cuSPARSE SpSV (analysis once) | - | - | - |
| cuSPARSE SpSM (with analysis) | - | - | - |

GPU groups: profiled GPU time per kernel name (GROUPS in make_plots.py), as shares of the median call. Host / launch gaps = median call time - profiled GPU time, floored at 0. The profiler locks the clocks, so this is a rough split, not a timing.
