Roofline: RTX 5060 Ti, fp64 peak 370 Gflop/s, DRAM 448 GB/s (G = 10^9)

| label | group | ms (median) | time from | Gflop | GB | flop/B | Gflop/s | GB/s | % of roof |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| plain port |  | 15516.737 | CSV | 5105.00 | 406.18 | 12.5682 | 329.00 | 26.2 | 89% |
| warp per row |  | 2272.346 | CSV | 205.57 | 405.00 | 0.5076 | 90.47 | 178.2 | 40% |
| parallel dot |  | 1130.898 | CSV | 206.66 | 403.15 | 0.5126 | 182.74 | 356.5 | 80% |
| int32 indices |  | 1061.767 | CSV | 178.26 | 326.23 | 0.5464 | 167.89 | 307.3 | 69% |
| early fusion |  | 1231.214 | CSV | 224.36 | 311.05 | 0.7213 | 182.22 | 252.6 | 56% |
| CSR-stream |  | 1527.666 | CSV | 255.75 | 326.24 | 0.7839 | 167.41 | 213.6 | 48% |
| 8x4 lanes |  | 792.252 | CSV | 77.56 | 326.21 | 0.2378 | 97.89 | 411.7 | 92% |
| fusion |  | 765.182 | CSV | 94.61 | 311.03 | 0.3042 | 123.64 | 406.5 | 91% |
| fp32 values |  | 686.436 | CSV | 97.40 | 255.56 | 0.3811 | 141.89 | 372.3 | 83% |
| symmetric half |  | 651.353 | CSV | 94.13 | 225.61 | 0.4172 | 144.51 | 346.4 | 77% |
| FMA lanes |  | 552.692 | CSV | 70.32 | 214.15 | 0.3283 | 127.22 | 387.5 | 86% |
| deferred x |  | 538.169 | CSV | 71.68 | 208.47 | 0.3438 | 133.19 | 387.4 | 86% |

MEASURED counts of one call: flops = executed fp64 add + mul + 2 x FMA (thread level, all kernels; Nsight Compute kernel by kernel, job 15222, 15479); bytes = DRAM read + write of the whole call with warm caches (range replay, caches not flushed, job 15463, 15480). Time: median of 3 jobs x 10 calls; whisker from the envelope of the per-job 95% CIs.
