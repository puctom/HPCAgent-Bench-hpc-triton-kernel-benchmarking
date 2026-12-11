# Stall reasons per kernel class, v5, L (% of PC samples)

| kernel class | kernels sampled | samples | FP64 queue full (TEX throttle) | waiting for an FP64 / shared-mem result | barrier (block-wide sync) | waiting for memory (L2/DRAM) | shared-mem / MIO queue full | load/store queue full | draining stores at exit | other |
|---|---|---|---|---|---|---|---|---|---|---|
| cuFFT | 24 | 377442 | 54.88 | 14.81 | 22.95 | 3.516 | 0.4488 | 0.3701 | 0.1719 | 2.848 |
| zero-fill | 4 | 4171 | 0 | 6.617 | 0 | 25.51 | 18.82 | 21.65 | 23.35 | 4.052 |
| scatter | 4 | 5802 | 0 | 8.549 | 12 | 20.04 | 28.32 | 18.11 | 9.255 | 3.723 |
| V multiply | 4 | 14349 | 0.453 | 14.76 | 10.07 | 43.6 | 7.798 | 5.513 | 4.014 | 13.79 |
| gather-accumulate | 4 | 11513 | 0 | 11.87 | 5.507 | 42.51 | 16.91 | 18.01 | 1.563 | 3.631 |

Nsight Compute --set full (warp-state PC sampling, smsp__pcsamp_warps_issue_stalled_*), the first 40 kernels of one call (4 chunks of the same kernel sequence). On GeForce GPUs FP64 instructions are queued like texture/MIO work, so a full FP64 queue shows up as TEX throttle.
