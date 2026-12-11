# SeisSol combined Triton stack at XL

**The combined stack took 32.28 ms versus 238.46 ms for the original dense Triton port, a 7.39× speedup and 86.5% less time.** The matched rounds gave 7.42× and 7.36×. These are whole-update GPU-event medians for the official 442,500-cell FP32 XL workload measured on one RTX 5060 Ti. The overall number divides the across-round medians.

| Variant | Round 1 median [95% CI] | Round 2 median [95% CI] | Across-round median |
| --- | ---: | ---: | ---: |
| Original dense Triton port | 238.755 [238.731, 238.781] ms | 238.166 [238.134, 238.175] ms | 238.461 ms |
| Previous XL winner | 32.882 [32.742, 33.012] ms | 32.827 [32.778, 32.867] ms | 32.855 ms |
| Previous winner plus 16-cell tiled scratch | 33.196 [32.998, 33.329] ms | 31.635 [31.470, 31.725] ms | 32.415 ms |
| Tiled scratch plus column runs | 32.193 [31.864, 32.399] ms | 32.374 [32.030, 32.675] ms | 32.283 ms |

The combined stack retains sparse stiffness with four-row input reuse, 2,560-cell chunks, 128-entry two-warp stiffness tiles, and contiguous sparse flux. It adds the 16-cell scratch layout and an encoding for four consecutive nonzero stiffness columns. It improved on the previous XL winner by **2.1% and 1.4%** in the matched rounds. Tiled scratch alone was 0.9% slower and 3.6% faster than that winner. Column runs were 3.0% faster and 2.3% slower relative to tiled scratch. The individual contributions varied by round, and tiled scratch alone recorded the lowest single-round median.

The ordinary-call CLI timer includes allocations, coefficient preparation, and dispatch on GPU-resident data. Upload, first call including JIT or cache loading, and input refresh are recorded separately. All four variants passed 34 NumPy checks each, including XL FP32 and smaller FP64 cases. All eight CLI runs passed compiled-reference validation and retained 20 paired device and host timings after one warmup. The combined variant peaked at 2.520 GiB of PyTorch GPU allocations during its NumPy probe versus 6.237 GiB for the original. Job 8975 completed in 17 min 11 s. The run logs contain NUL padding in some places. The source hashes, validation statuses, and all 160 sample pairs were verified from the ledger.

[Protocol and source provenance](protocol.md) · [Raw samples](samples.csv) · [Confidence intervals and variance](whole-summary.csv) · [Round 1 CLI plot](speedup-r1.pdf) · [Round 2 CLI plot](speedup-r2.pdf) · [Canon](canon.db) · [Ledger](ledger.db) · [Slurm accounting](slurm-accounting.txt)
