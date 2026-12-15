# Where one call's time goes, M (ms)

| version | harness median | cuFFT | torch scale / copy / index | zero-fill | scatter | V multiply | gather-accumulate | GPU busy | GPU idle (host) | kernels/call |
|---|---|---|---|---|---|---|---|---|---|---|
| v0 per band | 13.57 | 0.8003 | 0.1251 | 0.01968 | 0.06154 | 0.05171 | 0.05997 | 1.118 | 12.45 | 352 |
| v1 batched | 0.9307 | 0.4325 | 0.0297 | 0.007104 | 0.007232 | 0.01824 | 0.01027 | 0.5051 | 0.4256 | 14 |
| v3 no scale pass | 0.8894 | 0.4326 | 0.004352 | 0.007104 | 0.007264 | 0.02013 | 0.01018 | 0.4816 | 0.4078 | 12 |
| v4 L2 chunks | 0.9426 | 0.4329 | 0.00432 | 0.007136 | 0.00736 | 0.02035 | 0.0105 | 0.4826 | 0.46 | 12 |
| v5 fewer host ops | 0.8682 | 0.4472 | 0 | 0.007424 | 0.00736 | 0.02112 | 0.009184 | 0.4923 | 0.3759 | 10 |

Bar length = harness median (canon.db, 20 validated calls). Kernel classes = Nsight Systems kernel time of the median of 3 profiled calls; idle = harness median minus GPU busy time (the GPU waits for the host).
