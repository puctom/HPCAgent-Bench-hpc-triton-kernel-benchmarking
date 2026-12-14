| label | group | ms (95% CI) | Triton plain port ms (95% CI) | speedup (interval) |
|---|---|---:|---:|---:|
| plain port |  | 4442.924 (4440.964–4445.366) | 4442.924 (4440.964–4445.366) | 1.00 (1.00–1.00) |
| GPU tuning |  | 1955.911 (1954.931–1956.783) | 4442.924 (4440.964–4445.366) | 2.27 (2.27–2.27) |
| table exp |  | 669.438 (667.757–669.702) | 4442.924 (4440.964–4445.366) | 6.64 (6.63–6.66) |
| A |  | 486.296 (484.246–488.694) | 4442.924 (4440.964–4445.366) | 9.14 (9.09–9.18) |
| AIT |  | 393.024 (391.348–395.682) | 4442.924 (4440.964–4445.366) | 11.30 (11.22–11.36) |
| AIT+B |  | 305.592 (304.789–306.482) | 4442.924 (4440.964–4445.366) | 14.54 (14.49–14.59) |
| R6 |  | 269.071 (268.483–269.526) | 4442.924 (4440.964–4445.366) | 16.51 (16.48–16.56) |
| Rodinia CUDA |  | 2727.924 (2726.633–2729.491) | 4442.924 (4440.964–4445.366) | 1.63 (1.63–1.63) |
| Numba, 48-core CPU |  | 2700.123 (2697.353–2714.135) | 4442.924 (4440.964–4445.366) | 1.65 (1.64–1.65) |

Median of all timed calls (3 jobs x 10 for every version and cuSPARSE; Numba: repeat 1, 20 calls). Interval: envelope of the per-job 95% CIs of the median; speedup interval = baseline_lo / ms_hi .. baseline_hi / ms_lo.

### Time breakdown (ms of the median call; rough, from the Nsight Compute capture)

| label | force kernel | other GPU |
|---|---:|---:|
| plain port | 4442.92 | 0.00 |
| GPU tuning | 1955.91 | 0.00 |
| table exp | 665.96 | 3.47 |
| A | 474.60 | 11.69 |
| AIT | 363.27 | 29.75 |
| AIT+B | 274.53 | 31.06 |
| R6 | 260.71 | 8.36 |
| Rodinia CUDA | 2727.92 | 0.00 |
| Numba, 48-core CPU | - | - |

GPU groups: profiled GPU time per kernel name (GROUPS in make_plots.py), as shares of the median call. Host / launch gaps = median call time - profiled GPU time, floored at 0. The profiler locks the clocks, so this is a rough split, not a timing.
