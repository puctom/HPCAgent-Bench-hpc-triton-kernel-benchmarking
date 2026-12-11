# Ordinary calls at FP32 L

The 2,560-cell chunk had the shortest median in both rounds. Against the matched 2,048-cell control it saved 0.038 and 0.051 ms per call (0.42% and 0.56%). It was selected by the predeclared mean-of-round-medians rule. Round two reversed the order. The control is byte-identical to the 128-entry, 2-warp winner of the previous experiment.

| Cells per chunk | GPU launches per update | Temporary (MiB) | Round 1 median [95% CI], ms | Round 2 median [95% CI], ms |
| ---: | ---: | ---: | ---: | ---: |
| 1,536 | 121 | 13.29 | 9.317 [9.272, 9.387] | 9.184 [9.160, 9.225] |
| 2,048 | 91 | 17.72 | 9.072 [9.067, 9.077] | 9.080 [9.076, 9.092] |
| **2,560** | **73** | **22.15** | **9.034 [9.025, 9.045]** | **9.030 [9.023, 9.044]** |
| 3,072 | 61 | 26.58 | 9.266 [9.258, 9.270] | 9.273 [9.266, 9.281] |

Launch counts come from one coefficient pack and two launches per chunk, including the tail. Temporary size is 3 × chunk × 84 × 9 FP32 values. All four sources passed 30 NumPy checks apiece. All eight CLI measurements validated against the compiled reference, with 20 retained host and GPU sample pairs per run and one timing warmup. Timing includes allocation, metadata packing and chunk dispatch with resident inputs. Initial transfers, compilation and reference checks precede steady-state timing. This stage did not independently time each setup component or collect traffic counters.

Job 7548 completed in 4 min 12 s on studgpu-node01, RTX 5060 Ti. This exploratory comparison uses 90,762 cells and official order-7 sparse inputs. Round-specific median intervals use all 20 calls, 9,999 percentile-bootstrap resamples and seed 0. The sweep measures the chosen candidates on the same samples used for selection.

[GPU and host medians, variance and intervals](whole-summary.csv) · [Raw ledger](ledger.db) · [Plot](runtime.pdf) · [Winning implementation](sources/c2560.py) · [Protocol](../protocol.md)
