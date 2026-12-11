# Where one call's time goes, L (ms)

| version | harness median | cuFFT | torch scale / copy / index | zero-fill | scatter | V multiply | gather-accumulate | GPU busy | GPU idle (host) | kernels/call |
|---|---|---|---|---|---|---|---|---|---|---|
| v0 per band | 75.82 | 37.44 | 2.441 | 0.4502 | 0.8962 | 1.205 | 1.397 | 43.83 | 31.98 | 1886 |
| v1 batched | 46.18 | 33.16 | 5.223 | 1.153 | 0.9681 | 2.648 | 1.168 | 44.32 | 1.854 | 14 |
| v3 no scale pass | 40.9 | 33.16 | 0.007744 | 1.151 | 0.9673 | 2.624 | 1.154 | 39.07 | 1.833 | 12 |
| v4 L2 chunks | 39.07 | 33.71 | 0.007872 | 0.4434 | 0.7119 | 1.13 | 0.8218 | 36.83 | 2.239 | 372 |
| v5 fewer host ops | 39.05 | 33.72 | 0 | 0.4425 | 0.7239 | 1.131 | 0.876 | 36.9 | 2.154 | 370 |

Bar length = harness median (canon.db, 20 validated calls). Kernel classes = Nsight Systems kernel time of the median of 3 profiled calls; idle = harness median minus GPU busy time (the GPU waits for the host).
