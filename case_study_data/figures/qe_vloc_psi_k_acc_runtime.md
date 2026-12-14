| label | group | ms (95% CI) | Triton plain port ms (95% CI) | speedup (interval) |
|---|---|---:|---:|---:|
| plain port |  | 124.890 (124.795–128.041) | 124.890 (124.795–128.041) | 1.00 (0.97–1.03) |
| batched bands |  | 228.486 (228.374–228.584) | 124.890 (124.795–128.041) | 0.55 (0.55–0.56) |
| pruned FFT |  | 385.111 (385.001–385.507) | 124.890 (124.795–128.041) | 0.32 (0.32–0.33) |
| unscaled FFT |  | 184.850 (184.724–184.964) | 124.890 (124.795–128.041) | 0.68 (0.67–0.69) |
| L2 chunks |  | 82.775 (81.652–84.444) | 124.890 (124.795–128.041) | 1.51 (1.48–1.57) |
| xfill |  | 85.465 (85.391–85.998) | 124.890 (124.795–128.041) | 1.46 (1.45–1.50) |
| CuPy cuFFT |  | 100.376 (97.982–106.251) | 124.890 (124.795–128.041) | 1.24 (1.17–1.31) |
| fused fill |  | 68.212 (68.131–68.901) | 124.890 (124.795–128.041) | 1.83 (1.81–1.88) |
| FFT callback |  | 73.616 (73.551–73.823) | 124.890 (124.795–128.041) | 1.70 (1.69–1.74) |
| Numba, 48-core CPU |  | 4148.913 (4078.783–4195.702) | 124.890 (124.795–128.041) | 0.03 (0.03–0.03) |

Median of all timed calls (3 jobs x 10 for every version and cuSPARSE; Numba: repeat 1, 20 calls). Interval: envelope of the per-job 95% CIs of the median; speedup interval = baseline_lo / ms_hi .. baseline_hi / ms_lo.

### Time breakdown (ms of the median call; rough, from the Nsight Compute capture)

| label | FFT (cuFFT) | multiply by v | scatter / fill / gather | other GPU | host / launch gaps |
|---|---:|---:|---:|---:|---:|
| plain port | 60.25 | 13.84 | 19.00 | 31.80 | 0.00 |
| batched bands | 129.90 | 22.56 | 19.34 | 52.06 | 4.63 |
| pruned FFT | 96.98 | 22.59 | 18.58 | 238.72 | 8.24 |
| unscaled FFT | 129.85 | 22.49 | 19.35 | 9.48 | 3.68 |
| L2 chunks | 52.49 | 12.32 | 14.95 | 3.01 | 0.00 |
| xfill | 53.04 | 12.48 | 19.94 | 0.01 | 0.00 |
| CuPy cuFFT | 62.35 | 14.76 | 19.70 | 3.57 | 0.00 |
| fused fill | 42.63 | 10.10 | 15.46 | 0.02 | 0.00 |
| FFT callback | 62.37 | 10.98 | 0.01 | 0.25 | 0.00 |
| Numba, 48-core CPU | - | - | - | - | - |

GPU groups: profiled GPU time per kernel name (GROUPS in make_plots.py), as shares of the median call. Host / launch gaps = median call time - profiled GPU time, floored at 0. The profiler locks the clocks, so this is a rough split, not a timing.
