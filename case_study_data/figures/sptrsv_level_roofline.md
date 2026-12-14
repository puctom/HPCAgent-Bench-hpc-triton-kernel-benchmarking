Roofline: RTX 5060 Ti, fp64 peak 370 Gflop/s, DRAM 448 GB/s (G = 10^9)

| label | group | ms (median) | time from | Gflop | GB | flop/B | Gflop/s | GB/s | % of roof |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| level launches |  | 257.173 | CSV | 8.74 | 0.76 | 11.5034 | 33.98 | 3.0 | 9% |
| GPU levels |  | 142.964 | CSV | 8.74 | 0.77 | 11.3626 | 61.13 | 5.4 | 17% |
| sync-free |  | 19.783 | CSV | 2.18 | 0.50 | 4.3392 | 110.44 | 25.5 | 30% |
| row blocks |  | 31.646 | CSV | 5.82 | 0.51 | 11.4642 | 183.90 | 16.0 | 50% |
| NaN marker |  | 16.292 | CSV | 2.18 | 0.50 | 4.4131 | 134.11 | 30.4 | 36% |
| vector rows |  | 5.497 | CSV | 0.90 | 0.49 | 1.8191 | 163.08 | 89.7 | 44% |
| grid barrier |  | 11.368 | CSV | 0.93 | 0.49 | 1.8910 | 82.14 | 43.4 | 22% |
| row tiles |  | 9.444 | CSV | 0.93 | 0.56 | 1.6595 | 98.89 | 59.6 | 27% |

MEASURED counts (Nsight Compute, job 15222, one call): flops = executed fp64 add + mul + 2 x FMA (thread level, all kernels of the call); bytes = DRAM read + write. Time: median of 3 jobs x 10 calls; whisker from the envelope of the per-job 95% CIs.
