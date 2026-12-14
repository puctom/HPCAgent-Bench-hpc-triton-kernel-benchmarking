Roofline: RTX 5060 Ti, fp32 peak 23,704 Gflop/s, DRAM 448 GB/s (G = 10^9)

| label | group | ms (median) | time from | Gflop | GB | flop/B | Gflop/s | GB/s | % of roof |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| plain port |  | 124.890 | CSV | 155.65 | 52.55 | 2.9621 | 1246.33 | 420.8 | 94% |
| batched bands |  | 228.486 | CSV | 152.55 | 82.11 | 1.8579 | 667.65 | 359.3 | 80% |
| pruned FFT |  | 385.111 | CSV | 118.33 | 133.08 | 0.8892 | 307.27 | 345.6 | 77% |
| unscaled FFT |  | 184.850 | CSV | 146.92 | 65.77 | 2.2339 | 794.81 | 355.8 | 79% |
| L2 chunks |  | 82.775 | CSV | 146.92 | 38.59 | 3.8076 | 1774.95 | 466.2 | 104% |
| xfill |  | 85.465 | CSV | 146.92 | 41.19 | 3.5665 | 1719.08 | 482.0 | 108% |
| CuPy cuFFT |  | 100.376 | CSV | 146.92 | 39.29 | 3.7394 | 1463.70 | 391.4 | 87% |
| fused fill |  | 68.212 | CSV | 146.92 | 40.68 | 3.6117 | 2153.87 | 596.4 | 133% |
| FFT callback |  | 73.616 | CSV | 146.92 | 36.84 | 3.9880 | 1995.76 | 500.4 | 112% |

MEASURED counts (Nsight Compute, job 15222, one call): flops = executed fp32 add + mul + 2 x FMA (thread level, all kernels of the call); bytes = DRAM read + write. Time: median of 3 jobs x 10 calls; whisker from the envelope of the per-job 95% CIs.
