Roofline: RTX 5060 Ti, fp32 peak 23,704 Gflop/s, DRAM 448 GB/s (G = 10^9)

| label | group | ms (median) | time from | Gflop | GB | flop/B | Gflop/s | GB/s | % of roof |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| plain port |  | 124.890 | CSV | 155.65 | 48.84 | 3.1868 | 1246.33 | 391.1 | 87% |
| batched bands |  | 228.486 | CSV | 152.55 | 83.61 | 1.8245 | 667.65 | 365.9 | 82% |
| pruned FFT |  | 385.111 | CSV | 118.33 | 136.25 | 0.8685 | 307.27 | 353.8 | 79% |
| unscaled FFT |  | 184.850 | CSV | 146.92 | 67.07 | 2.1904 | 794.81 | 362.9 | 81% |
| L2 chunks |  | 82.775 | CSV | 146.92 | 30.65 | 4.7942 | 1774.95 | 370.2 | 83% |
| xfill |  | 85.465 | CSV | 146.92 | 32.76 | 4.4854 | 1719.08 | 383.3 | 86% |
| CuPy cuFFT |  | 100.376 | CSV | 146.92 | 25.91 | 5.6699 | 1463.70 | 258.2 | 58% |
| fused fill |  | 68.212 | CSV | 146.92 | 28.02 | 5.2431 | 2153.87 | 410.8 | 92% |
| FFT callback |  | 73.616 | CSV | 146.92 | 21.65 | 6.7858 | 1995.76 | 294.1 | 66% |

MEASURED counts of one call: flops = executed fp32 add + mul + 2 x FMA (thread level, all kernels; Nsight Compute kernel by kernel, job 15222); bytes = DRAM read + write of the whole call with warm caches (range replay, caches not flushed, job 15463). Time: median of 3 jobs x 10 calls; whisker from the envelope of the per-job 95% CIs.
