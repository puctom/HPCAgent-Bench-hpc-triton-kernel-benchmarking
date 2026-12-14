| label | group | ms (95% CI) | Triton original ms (95% CI) | speedup (interval) |
|---|---|---:|---:|---:|
| original |  | 237.881 (237.805–238.091) | 237.881 (237.805–238.091) | 1.00 (1.00–1.00) |
| sparsestiffness |  | 48.396 (48.300–48.659) | 237.881 (237.805–238.091) | 4.92 (4.89–4.93) |
| blocked |  | 42.566 (42.508–42.964) | 237.881 (237.805–238.091) | 5.59 (5.54–5.60) |
| fourrows |  | 34.368 (34.310–34.737) | 237.881 (237.805–238.091) | 6.92 (6.85–6.94) |
| sparseflux |  | 32.405 (32.154–36.152) | 237.881 (237.805–238.091) | 7.34 (6.58–7.40) |
| columnruns |  | 32.038 (30.948–34.874) | 237.881 (237.805–238.091) | 7.42 (6.82–7.69) |
| densegemm |  | 102.076 (101.965–102.491) | 237.881 (237.805–238.091) | 2.33 (2.32–2.34) |
| blockgemm |  | 46.396 (46.304–46.864) | 237.881 (237.805–238.091) | 5.13 (5.07–5.14) |
| fused |  | 40.135 (40.063–40.388) | 237.881 (237.805–238.091) | 5.93 (5.89–5.94) |
| Numba, 48-core CPU |  | 241.360 (232.631–271.199) | 237.881 (237.805–238.091) | 0.99 (0.88–1.02) |

Median of all timed calls (3 jobs x 10 for every version and cuSPARSE; Numba: repeat 1, 20 calls). Interval: envelope of the per-job 95% CIs of the median; speedup interval = baseline_lo / ms_hi .. baseline_hi / ms_lo.

### Time breakdown (ms of the median call; rough, from the Nsight Compute capture)

| label | stiffness | flux | stiffness + flux fused |
|---|---:|---:|---:|
| original | 221.98 | 15.90 | 0.00 |
| sparsestiffness | 32.42 | 15.97 | 0.00 |
| blocked | 29.50 | 13.07 | 0.00 |
| fourrows | 21.25 | 13.12 | 0.00 |
| sparseflux | 20.20 | 12.21 | 0.00 |
| columnruns | 19.15 | 12.89 | 0.00 |
| densegemm | 88.74 | 13.34 | 0.00 |
| blockgemm | 33.30 | 13.09 | 0.00 |
| fused | 0.00 | 0.00 | 40.13 |
| Numba, 48-core CPU | - | - | - |

GPU groups: profiled GPU time per kernel name (GROUPS in make_plots.py), as shares of the median call. Host / launch gaps = median call time - profiled GPU time, floored at 0. The profiler locks the clocks, so this is a rough split, not a timing.
