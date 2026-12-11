# SeisSol at XL

**Shared stiffness loads with 2,560-cell blocking and CUDA graph replay finished in 35.69–35.70 ms.** At the full 442,500-cell FP32 XL workload, this cut elapsed time by **12.3% versus the previous blocked graph** and **24.9% versus unblocked sparse stiffness**. The gain from sharing input loads reproduced at roughly the same percentage as at L. All five arms ran on the same physical RTX 5060 Ti.

| Implementation | Round 1 GPU median [95% CI], ms | Round 2 GPU median [95% CI], ms |
|---|---:|---:|
| Unblocked sparse stiffness | 47.527 [47.516, 47.565] | 47.499 [47.477, 47.519] |
| 2,560-cell blocking, ordinary | 41.204 [41.190, 41.224] | 41.139 [41.131, 41.156] |
| 2,560-cell blocking, preallocated eager | 41.018 [41.007, 41.040] | 41.077 [41.059, 41.092] |
| 2,560-cell blocking, graph | 40.719 [40.711, 40.733] | 40.702 [40.691, 40.720] |
| **Shared stiffness loads, blocking + graph** | **35.696 [35.692, 35.699]** | **35.692 [35.688, 35.702]** |

[Plot](runtime.pdf) · [GPU and synchronized host medians, intervals and variance](whole-summary.csv) · [200 paired timing samples](samples.csv)

## What scaled

- **Blocking reduced time and temporary capacity.** Ordinary blocking cut about 6.3 ms from the XL resident update. The three-direction temporary shrank from 3.74 GiB to 22.15 MiB. In the NumPy checks active PyTorch device allocations peaked at 6.24 GiB for unblocked and 2.52–2.53 GiB for the blocked variants. The timed blocking comparison includes the tuned stiffness tile and warp count.
- **Replay added a small steady-state gain to the tuned blocking.** With scratch already allocated, replay saved 0.30–0.37 ms per update, or 0.7–0.9%. At XL the graph contains 347 GPU kernels per update. The prior L experiment demonstrated a much larger dispatch penalty for the 1,024-cell schedule. The XL comparison measures the 2,560-cell schedule. [Earlier graph comparison](../seissol-chunks-graphs-L-20261203/README.md)
- **Row reuse delivered most of the additional gain after blocking.** With the same chunk size, graph submission and flux kernel, it saved about 5.0 ms per update in both rounds. At L the profiler tied this change to 30.8% fewer stiffness load requests and roughly the same scalar arithmetic and external DRAM bytes. XL confirms the whole-update speedup. Hardware counters for the change come from L. [Stage profiles and counters](../seissol-graph-profile-L-20261203/README.md)
- **Replay needs enough resident updates to cover capture.** The previous blocked graph took 26.6–29.4 ms to capture and instantiate. Based on matched host medians it recovered its setup after about 57–68 updates versus ordinary calls and 75–100 versus preallocated eager. The counts include the first useful update and the difference in measured scratch setup. Row-reuse graph capture took 27.9–30.5 ms. Per-sample host-to-device refresh was about 412–416 ms and completed outside the timer. [Setup payback calculations](graph-payback.csv)

## Validation and scope

Each arm passed 34 NumPy comparisons, including the full XL FP32 workload and smaller FP64, strided, irregular-sparsity and repeated-update cases. The ledger records successful compiled-reference validation for all ten CLI runs, with 20 retained host/GPU sample pairs after one warmup per run and the variant order reversed in round two. Two CLI text logs have NUL-filled spans. Their validation status and complete samples were recovered from the ledger, and implementation hashes match the archived sources. The GPU job completed in 21 min 12 s with 24 GiB of Slurm host memory and an observed batch MaxRSS of 12,097,716 KiB. The focus was the resident GPU kernel. FP64 performance, CPU performance and solver-level timings remain unmeasured at XL in this study. [Timing ledger](ledger.db) · [Slurm accounting](slurm-accounting.txt) · [Protocol and reproduction](protocol.md)

[What we learned across the SeisSol studies](lessons.md)
