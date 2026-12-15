# Stall reasons per kernel class, v5, L (% of PC samples)

| kernel class | kernels sampled | samples | FP64 queue full (TEX throttle) | waiting for an FP64 / shared-mem result | barrier (block-wide sync) | waiting for memory (L2/DRAM) | shared-mem / MIO queue full | load/store queue full | draining stores at exit | other |
|---|---|---|---|---|---|---|---|---|---|---|
| cuFFT | 24 | 377616 | 54.92 | 14.76 | 22.9 | 3.647 | 0.4444 | 0.3146 | 0.1634 | 2.842 |
| zero-fill | 4 | 4222 | 0 | 7.579 | 0 | 25.06 | 20.37 | 20.37 | 22.31 | 4.311 |
| scatter | 4 | 5856 | 0 | 9.409 | 12 | 19.98 | 27.73 | 17.76 | 9.46 | 3.654 |
| V multiply | 4 | 14400 | 0.4097 | 15.53 | 10.55 | 42.92 | 7.507 | 5.736 | 4.236 | 13.11 |
| gather-accumulate | 4 | 11500 | 0 | 11.52 | 5.87 | 43.82 | 16.95 | 16.71 | 1.557 | 3.574 |

Nsight Compute --set full (warp-state PC sampling, smsp__pcsamp_warps_issue_stalled_*), the first 40 kernels of one call (4 chunks of the same kernel sequence). On GeForce GPUs FP64 instructions are queued like texture/MIO work, so a full FP64 queue shows up as TEX throttle.
