# Repeated SeisSol updates on fixed GPU buffers

Each entry is a whole-update GPU median with its 95% bootstrap interval in milliseconds. All modes use the same input refresh outside the timer and perform coefficient packing on each update. One graph replay submits the full captured sequence.

| Cells | Mode | Round 1 [95% CI], ms | Round 2 [95% CI], ms |
| ---: | --- | ---: | ---: |
| 1,024 | ordinary | 13.765 [13.722, 13.841] | 13.240 [13.175, 13.305] |
| 1,024 | eager | 13.634 [13.604, 13.754] | 14.268 [14.199, 14.348] |
| 1,024 | graph | 8.841 [8.839, 8.846] | 8.844 [8.842, 8.845] |
| 2,048 | ordinary | 9.090 [9.074, 9.101] | 9.084 [9.073, 9.095] |
| 2,048 | eager | 9.014 [9.009, 9.022] | 9.003 [8.996, 9.010] |
| 2,048 | graph | 8.701 [8.699, 8.705] | 8.722 [8.719, 8.726] |
| 2,560 | ordinary | 9.047 [9.035, 9.068] | 9.061 [9.049, 9.078] |
| 2,560 | eager | 8.981 [8.973, 8.994] | 8.970 [8.966, 8.982] |
| 2,560 | graph | 8.678 [8.676, 8.681] | 8.667 [8.666, 8.668] |

## Graph setup and amortization

Capture time includes graph construction and instantiation after Triton warmup and allocation of stable input buffers. First and second refer to the initial validation plan and the subsequent timing plan created in the same process. First-update and persistent scratch costs are included in the break-even estimates. Positive savings are per update, using synchronized host medians. The counts include the first useful update and apply to this GPU, runtime, and capture method.

| Cells | Round | Control | Plan | Capture (ms) | Steady host saving (ms) | Estimated updates to break even |
| ---: | ---: | --- | --- | ---: | ---: | ---: |
| 1,024 | 1 | ordinary | first | 16.606 | 4.927 | 4 |
| 1,024 | 1 | ordinary | second | 13.725 | 4.927 | 3 |
| 1,024 | 1 | eager | first | 16.606 | 4.789 | 4 |
| 1,024 | 1 | eager | second | 13.725 | 4.789 | 3 |
| 1,024 | 2 | ordinary | first | 16.618 | 4.403 | 4 |
| 1,024 | 2 | ordinary | second | 14.033 | 4.403 | 4 |
| 1,024 | 2 | eager | first | 16.618 | 5.423 | 4 |
| 1,024 | 2 | eager | second | 14.033 | 5.423 | 3 |
| 2,048 | 1 | ordinary | first | 11.095 | 0.391 | 29 |
| 2,048 | 1 | ordinary | second | 7.480 | 0.391 | 20 |
| 2,048 | 1 | eager | first | 11.095 | 0.317 | 35 |
| 2,048 | 1 | eager | second | 7.480 | 0.317 | 24 |
| 2,048 | 2 | ordinary | first | 11.557 | 0.369 | 32 |
| 2,048 | 2 | ordinary | second | 7.431 | 0.369 | 21 |
| 2,048 | 2 | eager | first | 11.557 | 0.280 | 42 |
| 2,048 | 2 | eager | second | 7.431 | 0.280 | 27 |
| 2,560 | 1 | ordinary | first | 10.070 | 0.369 | 28 |
| 2,560 | 1 | ordinary | second | 5.969 | 0.369 | 17 |
| 2,560 | 1 | eager | first | 10.070 | 0.304 | 34 |
| 2,560 | 1 | eager | second | 5.969 | 0.304 | 20 |
| 2,560 | 2 | ordinary | first | 9.928 | 0.388 | 27 |
| 2,560 | 2 | ordinary | second | 6.238 | 0.388 | 17 |
| 2,560 | 2 | eager | first | 9.928 | 0.302 | 34 |
| 2,560 | 2 | eager | second | 6.238 | 0.302 | 21 |

## Validation and evidence

Each of the 9 combinations passed 34 NumPy checks, covering official full-size FP32, small FP64, strides, repeated in-place updates, coefficient edge cases and input immutability. Two updates to a strided batch of chunk size plus one changed the field, stiffness sparsity and flux values in place after binding, exercising the tail and input-address contract in both precisions. All 18 CLI runs passed compiled-reference validation, with both initial and later-call checks and 20 retained host/device pairs per run.

Setup JSONL files hold the initial validation plan and then the timed plan. The first capture in a fresh process can have additional lazy initialization costs. The two rows per plan type and chunk across rounds provide observed setup costs. They do not estimate a population distribution of setup times. Hardware counters and timelines were not collected in this experiment.

[All host and GPU intervals and variances](whole-summary.csv) · [Individual call times](samples.csv) · [Break-even inputs](payback.csv) · [Plot](runtime.pdf) · [Raw ledger](ledger.db) · [Protocol](../protocol.md) · [Reproduction](../reproduce.md)
