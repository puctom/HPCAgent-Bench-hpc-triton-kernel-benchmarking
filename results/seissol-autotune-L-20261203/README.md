# SeisSol stiffness tile and warp tuning at L

**128 entries per stiffness program with 2 warps was fastest at 9.09 ms.** It reduced whole-call GPU time by 5.3–5.4% against the matched 256-entry, 4-warp control. All variants use the 2,048-cell chunk schedule.

Slurm job 7547 completed in 5 min 52 s on one RTX 5060 Ti. The workload was FP32 at L with 90,762 cells. Round two reversed the configuration order.

| Stiffness entries per program | Warps | Round 1 median [95% CI], ms | Round 2 median [95% CI], ms |
| --- | ---: | ---: | ---: |
| 64 | 2 | 11.222 [11.215, 11.235] | 11.226 [11.220, 11.235] |
| 64 | 4 | 18.817 [18.803, 18.828] | 18.825 [18.810, 18.832] |
| **128** | **2** | **9.092 [9.082, 9.109]** | **9.090 [9.084, 9.102]** |
| 128 | 4 | 10.952 [10.947, 10.957] | 10.915 [10.902, 10.918] |
| 256 | 2 | 9.822 [9.817, 9.844] | 9.790 [9.782, 9.799] |
| 256 | 4 | 9.597 [9.588, 9.607] | 9.610 [9.597, 9.631] |

The preferred warp count depends on tile size. Two warps won at 128 entries, and four won at 256. All six configurations passed 30 NumPy comparisons each, including full L FP32, smaller FP64, strided, dense, irregular and zero coefficients, repeated updates and input immutability. All twelve timed runs recorded successful compiled-reference validation before and after timing. Each round used one warmup and 20 retained calls. The analysis verified actual measured source hashes against the archived files.

Whole-call timing includes scratch allocation, coefficient packing and all chunk dispatch with device-resident inputs. Host and GPU raw samples, variances and bootstrap intervals are preserved. The winning configuration was selected using these same samples. This is an L exploration of six stiffness configurations. Flux tile tuning and a fresh confirmation run remain unmeasured.

Two text logs (b64w4-r1.log and b256w4-r1.log) have NUL-filled sections. Their validation status and complete raw timing samples remain in ledger.db. Hardware counters were not collected for this sweep, so the cause of each timing difference remains unverified.

[Runtime plot](runtime.pdf) · [Host and GPU statistics](whole-summary.csv) · [Winner source](sources/b128w2.py) · [Raw ledger](ledger.db) · [Protocol and reproduction](protocol.md) · [Slurm log](slurm-7547.log)
