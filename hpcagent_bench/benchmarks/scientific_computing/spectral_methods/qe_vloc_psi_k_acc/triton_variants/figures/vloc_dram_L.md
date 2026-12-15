# DRAM traffic of one call, L, fp64 (GB)

| version | cuFFT | torch scale / copy / index | zero-fill | scatter | V multiply | gather-accumulate | total DRAM | L2 traffic GB | mean L2 hit % |
|---|---|---|---|---|---|---|---|---|---|
| v0 per band | 3.019 | 1.505 | 0.0005125 | 0.1486 | 0.7527 | 0.2505 | 5.676 | 13.66 | 36.51 |
| v1 batched | 5.94 | 1.978 | 0.4811 | 0.2128 | 0.9874 | 0.2877 | 9.888 | 12.54 | 34.52 |
| v3 no scale pass | 5.941 | 0.0007895 | 0.4813 | 0.2128 | 0.986 | 0.2881 | 7.91 | 10.43 | 40.19 |
| v4 L2 chunks | 3.344 | 0.00079 | 0.03804 | 0.1268 | 0.6226 | 0.2064 | 4.338 | 10.41 | 43.31 |
| v5 fewer host ops | 3.338 | 0 | 0.03679 | 0.131 | 0.6229 | 0.2128 | 4.342 | 10.53 | 43.55 |

Reference line: 6.01 GB = 2 transforms x 3 passes x read+write of all 145 bands' grids (216000 points x 16 B), i.e. no reuse between cuFFT passes. Below it, passes hit in L2.
