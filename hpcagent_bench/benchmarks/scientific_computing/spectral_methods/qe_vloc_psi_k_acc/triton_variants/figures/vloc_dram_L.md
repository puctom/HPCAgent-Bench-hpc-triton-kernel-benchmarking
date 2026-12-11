# DRAM traffic of one call, L, fp64 (GB)

| version | cuFFT | torch scale / copy / index | zero-fill | scatter | V multiply | gather-accumulate | total DRAM | L2 traffic GB | mean L2 hit % |
|---|---|---|---|---|---|---|---|---|---|
| v0 per band | 3.018 | 1.505 | 0.0005023 | 0.1486 | 0.7528 | 0.2505 | 5.676 | 13.67 | 36.49 |
| v1 batched | 5.94 | 1.977 | 0.4814 | 0.2127 | 0.9864 | 0.2878 | 9.886 | 12.54 | 34.47 |
| v3 no scale pass | 5.94 | 0.0007898 | 0.4798 | 0.2134 | 0.9865 | 0.2881 | 7.908 | 10.43 | 40.19 |
| v4 L2 chunks | 3.335 | 0.00079 | 0.04372 | 0.1359 | 0.6216 | 0.2064 | 4.344 | 10.42 | 43.26 |
| v5 fewer host ops | 3.325 | 0 | 0.04134 | 0.1394 | 0.6222 | 0.2128 | 4.341 | 10.54 | 43.48 |

Reference line: 6.01 GB = 2 transforms x 3 passes x read+write of all 145 bands' grids (216000 points x 16 B), i.e. no reuse between cuFFT passes. Below it, passes hit in L2.
