Roofline: RTX 5060 Ti, fp64 peak 370 Gflop/s, DRAM 448 GB/s (G = 10^9)

| label | group | ms (median) | time from | Gflop | GB | flop/B | Gflop/s | GB/s | % of roof |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| level launches |  | 257.173 | CSV | 8.74 | 0.52 | 16.8237 | 33.98 | 2.0 | 9% |
| GPU levels |  | 142.964 | CSV | 8.74 | 0.53 | 16.6244 | 61.13 | 3.7 | 17% |
| sync-free |  | 19.783 | CSV | 2.18 | 0.51 | 4.3039 | 110.44 | 25.7 | 30% |
| row blocks |  | 31.646 | CSV | 5.82 | 0.51 | 11.3169 | 183.90 | 16.2 | 50% |
| NaN marker |  | 16.292 | CSV | 2.18 | 0.50 | 4.3683 | 134.11 | 30.7 | 36% |
| vector rows |  | 5.497 | CSV | 0.90 | 0.50 | 1.7917 | 163.08 | 91.0 | 44% |
| grid barrier |  | 11.368 | CSV | 0.93 | 0.49 | 1.8884 | 82.14 | 43.5 | 22% |
| row tiles |  | 9.444 | CSV | 0.93 | 0.55 | 1.7066 | 98.89 | 57.9 | 27% |

MEASURED counts of one call: flops = executed fp64 add + mul + 2 x FMA (thread level, all kernels; Nsight Compute kernel by kernel, job 15222); bytes = DRAM read + write of the whole call with warm caches (range replay, caches not flushed, job 15463). Time: median of 3 jobs x 10 calls; whisker from the envelope of the per-job 95% CIs.
