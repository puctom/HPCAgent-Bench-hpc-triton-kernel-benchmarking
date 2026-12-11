# Pipe and bandwidth use per kernel class, v5, L

| kernel class | share of GPU time % | FP64 pipe busy | DRAM bandwidth | instruction issue |
|---|---|---|---|---|
| cuFFT | 90.33 | 82.44 | 19.61 | 4.24 |
| zero-fill | 1.152 | 0 | 19.16 | 10.57 |
| scatter | 1.716 | 0 | 43.36 | 4.007 |
| V multiply | 3.701 | 48.69 | 89.6 | 9.719 |
| gather-accumulate | 3.104 | 5.824 | 36.55 | 2.621 |

Each value is the duration-weighted mean over that class's kernels in one call. FP64 pipe = sm__pipe_fp64_cycles_active (% of peak while the SM is active); DRAM = dram__throughput (% of 448 GB/s over the kernel's duration); issue = smsp__issue_active.
