# DRAM traffic of one call, L, fp32 (GB)

| version | cuFFT | torch scale / copy / index | zero-fill | scatter | V multiply | gather-accumulate | total DRAM | L2 traffic GB | mean L2 hit % |
|---|---|---|---|---|---|---|---|---|---|
| v3 no scale pass | 2.893 | 0.0007903 | 0.2301 | 0.1142 | 0.4846 | 0.1428 | 3.866 | 5.669 | 41.52 |
| v4 L2 chunks | 1.635 | 0.0007903 | 0.02665 | 0.06751 | 0.2845 | 0.1064 | 2.121 | 5.657 | 45.02 |
| v5 fewer host ops | 1.636 | 0 | 0.02894 | 0.06857 | 0.284 | 0.1093 | 2.127 | 5.75 | 45.39 |

Reference line: 3.01 GB = 2 transforms x 3 passes x read+write of all 145 bands' grids (216000 points x 8 B), i.e. no reuse between cuFFT passes. Below it, passes hit in L2.
