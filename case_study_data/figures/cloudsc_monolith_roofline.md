Roofline: RTX 5060 Ti, fp64 peak 370 Gflop/s, DRAM 448 GB/s (G = 10^9)

| label | group | ms (median) | time from | Gflop | GB | flop/B | Gflop/s | GB/s | % of roof |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| chunked |  | 624.963 | CSV | 115.21 | 33.76 | 3.4125 | 184.35 | 54.0 | 50% |
| persistent |  | 514.774 | CSV | 115.20 | 34.05 | 3.3828 | 223.78 | 66.2 | 60% |
| safediv |  | 483.764 | CSV | 112.50 | 34.11 | 3.2980 | 232.56 | 70.5 | 63% |
| skip |  | 418.015 | CSV | 100.65 | 34.06 | 2.9554 | 240.79 | 81.5 | 65% |
| sharedlog |  | 398.108 | CSV | 95.58 | 34.04 | 2.8081 | 240.10 | 85.5 | 65% |

MEASURED counts of one call: flops = executed fp64 add + mul + 2 x FMA (thread level, all kernels; Nsight Compute kernel by kernel, job 15222); bytes = DRAM read + write of the whole call with warm caches (range replay, caches not flushed, job 15463). Time: median of 3 jobs x 10 calls; whisker from the envelope of the per-job 95% CIs.
