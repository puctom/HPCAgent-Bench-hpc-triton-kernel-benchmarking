Roofline: RTX 5060 Ti, fp64 peak 370 Gflop/s, DRAM 448 GB/s (G = 10^9)

| label | group | ms (median) | time from | Gflop | GB | flop/B | Gflop/s | GB/s | % of roof |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| plain port |  | 15516.737 | CSV | 5105.00 | 401.73 | 12.7077 | 329.00 | 25.9 | 89% |
| warp per row |  | 2272.346 | CSV | 205.57 | 399.37 | 0.5147 | 90.47 | 175.8 | 39% |
| parallel dot |  | 1130.898 | CSV | 206.66 | 399.32 | 0.5175 | 182.74 | 353.1 | 79% |
| int32 indices |  | 1061.767 | CSV | 178.26 | 322.16 | 0.5533 | 167.89 | 303.4 | 68% |
| early fusion |  | 1231.214 | CSV | 224.36 | 306.87 | 0.7311 | 182.22 | 249.2 | 56% |
| CSR-stream |  | 1527.666 | CSV | 255.75 | 322.31 | 0.7935 | 167.41 | 211.0 | 47% |
| 8x4 lanes |  | 792.252 | CSV | 77.56 | 322.22 | 0.2407 | 97.89 | 406.7 | 91% |
| fusion |  | 765.182 | CSV | 94.61 | 306.89 | 0.3083 | 123.64 | 401.1 | 90% |
| fp32 values |  | 686.436 | CSV | 97.40 | 251.31 | 0.3876 | 141.89 | 366.1 | 82% |
| symmetric half |  | 651.353 | CSV | 94.13 | 221.29 | 0.4254 | 144.51 | 339.7 | 76% |

MEASURED counts (Nsight Compute, job 15222, one call): flops = executed fp64 add + mul + 2 x FMA (thread level, all kernels of the call); bytes = DRAM read + write. Time: median of 3 jobs x 10 calls; whisker from the envelope of the per-job 95% CIs.
