# DRAM traffic of one call, XL, fp32 (GB)

| version | cuFFT | torch scale / copy / index | zero-fill | scatter | V multiply | gather-accumulate | total DRAM | L2 traffic GB | mean L2 hit % |
|---|---|---|---|---|---|---|---|---|---|
| v3 no scale pass | 48.81 | 0.007817 | 3.975 | 2.046 | 8.356 | 2.573 | 65.77 | 94.5 | 44.48 |
| v4 L2 chunks | 27.65 | 0.007817 | 0.6385 | 1.628 | 6.649 | 2.207 | 38.78 | 94.46 | 43.32 |
| v5 fewer host ops | 27.65 | 0 | 0.631 | 1.947 | 6.629 | 2.641 | 39.5 | 96 | 42.89 |

Reference line: 49.68 GB = 2 transforms x 3 passes x read+write of all 225 bands' grids (2299968 points x 8 B), i.e. no reuse between cuFFT passes. Below it, passes hit in L2.
