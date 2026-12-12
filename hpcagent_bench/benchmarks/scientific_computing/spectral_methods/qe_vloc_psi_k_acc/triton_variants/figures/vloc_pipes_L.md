# Pipe and bandwidth use per kernel class, v5, L

| kernel class | share of GPU time % | FP64 pipe busy | DRAM bandwidth | instruction issue |
|---|---|---|---|---|
| cuFFT | 90.3 | 82.44 | 19.71 | 4.24 |
| zero-fill | 1.156 | 0 | 17.01 | 10.51 |
| scatter | 1.714 | 0 | 40.82 | 4.011 |
| V multiply | 3.713 | 48.44 | 89.53 | 9.683 |
| gather-accumulate | 3.113 | 5.815 | 36.49 | 2.621 |

Each value is the duration-weighted mean over that class's kernels in one call. FP64 pipe = sm__pipe_fp64_cycles_active (% of peak while the SM is active); DRAM = dram__throughput (% of 448 GB/s over the kernel's duration); issue = smsp__issue_active.
