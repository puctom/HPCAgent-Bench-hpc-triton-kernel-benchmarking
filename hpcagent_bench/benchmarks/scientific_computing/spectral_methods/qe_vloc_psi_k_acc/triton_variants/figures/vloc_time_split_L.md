# Where one call's time goes, L (ms)

| version | harness median | cuFFT | torch scale / copy / index | zero-fill | scatter | V multiply | gather-accumulate | GPU busy | GPU idle (host) | kernels/call |
|---|---|---|---|---|---|---|---|---|---|---|
| v0 per band | 75.82 | 38.66 | 2.531 | 0.4679 | 0.9227 | 1.259 | 1.444 | 45.29 | 30.53 | 1886 |
| v1 batched | 46.18 | 33.16 | 5.223 | 1.153 | 0.9681 | 2.648 | 1.168 | 44.32 | 1.854 | 14 |
| v3 no scale pass | 40.9 | 33.16 | 0.007744 | 1.151 | 0.9673 | 2.624 | 1.154 | 39.07 | 1.833 | 12 |
| v4 L2 chunks | 39.07 | 33.71 | 0.007872 | 0.4434 | 0.7119 | 1.13 | 0.8218 | 36.83 | 2.239 | 372 |
| v5 fewer host ops | 39.05 | 34.87 | 0 | 0.4668 | 0.7303 | 1.173 | 0.8992 | 38.14 | 0.9123 | 370 |

Bar length = harness median (canon.db, 20 validated calls). Kernel classes = Nsight Systems kernel time of the median of 3 profiled calls; idle = harness median minus GPU busy time (the GPU waits for the host).
