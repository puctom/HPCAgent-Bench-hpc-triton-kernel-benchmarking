| label | group | ms (95% CI) | Triton plain port ms (95% CI) | speedup (interval) |
|---|---|---:|---:|---:|
| plain port |  | 15516.737 (15480.799–15543.505) | 15516.737 (15480.799–15543.505) | 1.00 (1.00–1.00) |
| warp per row |  | 2272.346 (2268.342–2285.291) | 15516.737 (15480.799–15543.505) | 6.83 (6.77–6.85) |
| parallel dot |  | 1130.898 (1129.963–1141.026) | 15516.737 (15480.799–15543.505) | 13.72 (13.57–13.76) |
| int32 indices |  | 1061.767 (1060.519–1063.881) | 15516.737 (15480.799–15543.505) | 14.61 (14.55–14.66) |
| early fusion |  | 1231.214 (1229.714–1236.401) | 15516.737 (15480.799–15543.505) | 12.60 (12.52–12.64) |
| CSR-stream |  | 1527.666 (1526.369–1540.176) | 15516.737 (15480.799–15543.505) | 10.16 (10.05–10.18) |
| 8x4 lanes |  | 792.252 (791.328–819.635) | 15516.737 (15480.799–15543.505) | 19.59 (18.89–19.64) |
| fusion |  | 765.182 (763.183–767.321) | 15516.737 (15480.799–15543.505) | 20.28 (20.18–20.37) |
| fp32 values |  | 686.436 (683.471–688.613) | 15516.737 (15480.799–15543.505) | 22.60 (22.48–22.74) |
| symmetric half |  | 651.353 (649.797–655.503) | 15516.737 (15480.799–15543.505) | 23.82 (23.62–23.92) |
| FMA lanes |  | 552.692 (551.045–555.257) | 15516.737 (15480.799–15543.505) | 28.07 (27.88–28.21) |
| deferred x |  | 538.169 (537.440–539.327) | 15516.737 (15480.799–15543.505) | 28.83 (28.70–28.92) |
| Numba, 48-core CPU |  | 4701.824 (4684.610–4738.865) | 15516.737 (15480.799–15543.505) | 3.30 (3.27–3.32) |
| cuSPARSE + cuBLAS CG |  | 838.047 (837.803–841.435) | 15516.737 (15480.799–15543.505) | 18.52 (18.40–18.55) |

Median of all timed calls (3 jobs x 10 for every version and cuSPARSE; Numba: repeat 1, 20 calls). Interval: envelope of the per-job 95% CIs of the median; speedup interval = baseline_lo / ms_hi .. baseline_hi / ms_lo.

### Time breakdown (ms of the median call; rough, from the Nsight Compute capture)

| label | SpMV (+ fused dot) | dot products | vector updates | other GPU | host / launch gaps |
|---|---:|---:|---:|---:|---:|
| plain port | 14247.97 | 1153.50 | 114.55 | 0.72 | 0.00 |
| warp per row | 944.38 | 1208.52 | 118.70 | 0.75 | 0.00 |
| parallel dot | 965.57 | 43.48 | 121.08 | 0.77 | 0.00 |
| int32 indices | 899.58 | 42.55 | 113.21 | 6.42 | 0.00 |
| early fusion | 1105.61 | 1.69 | 117.56 | 6.36 | 0.00 |
| CSR-stream | 1368.64 | 41.73 | 110.99 | 6.30 | 0.00 |
| 8x4 lanes | 599.54 | 43.51 | 115.78 | 6.58 | 26.84 |
| fusion | 600.34 | 1.74 | 121.38 | 6.56 | 35.16 |
| fp32 values | 540.42 | 1.33 | 121.71 | 11.65 | 11.33 |
| symmetric half | 464.45 | 29.05 | 137.93 | 16.74 | 3.18 |
| FMA lanes | 361.06 | 1.28 | 137.91 | 16.76 | 35.69 |
| deferred x | 361.07 | 1.28 | 124.32 | 16.75 | 34.75 |
| Numba, 48-core CPU | - | - | - | - | - |
| cuSPARSE + cuBLAS CG | - | - | - | - | - |

GPU groups: profiled GPU time per kernel name (GROUPS in make_plots.py), as shares of the median call. Host / launch gaps = median call time - profiled GPU time, floored at 0. The profiler locks the clocks, so this is a rough split, not a timing.
