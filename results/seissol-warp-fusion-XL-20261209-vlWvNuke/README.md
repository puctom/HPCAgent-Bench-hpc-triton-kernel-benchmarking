# Warp-local stiffness and flux fusion at FP32 XL

**Fusion halved DRAM traffic and took 19–20% longer.** Both implementations used the official order-seven input with 442,500 cells and seed 0 on the same RTX 5060 Ti. The control is byte-identical to the final combined implementation from the cumulative XL ablation. The fused implementation keeps the intermediate in registers and uses warp shuffles to pass quantities to sparse flux. Both use scalar FP32 stiffness FMA and separate multiply and add in flux. [Protocol and reproduction](protocol.md) · [Source hashes](sources.sha256)

| Whole update, GPU-event median | Control, ms [95% CI] | Fused, ms [95% CI] | Fused / control [95% CI] |
| --- | ---: | ---: | ---: |
| Control first | 33.60 [33.35, 33.69] | 39.92 [39.90, 39.97] | 1.188 [1.185, 1.198] |
| Fused first | 33.15 [32.94, 33.19] | 39.94 [39.91, 39.98] | 1.205 [1.203, 1.212] |

Slurm job 11434 ran the repository CLI with one warmup and 20 retained host/device timing pairs per variant in each round. Both arms passed 34 NumPy checks including the full FP32 XL workload, and all four CLI runs passed compiled-reference validation before and after timing. Smaller FP64 probes used the two-stage fallback for the fused arm. The intervals are within-round percentile bootstrap intervals. [Raw samples](samples.csv) · [Timings and variance](whole-summary.csv) · [Bootstrap ratios](time-relative-to-scalar.csv) · [Validation status](status.csv) · [Job accounting](slurm-accounting.txt)

| Separate full-XL diagnostic captures | Two-stage control | Fused |
| --- | ---: | ---: |
| Triton launches per update | 348 | 3 |
| Summed GPU kernel time from Nsight Systems | 29.84 ms (19.38 stiffness + 10.45 flux + packing) | 39.36 ms |
| Nsight Compute DRAM reads | 2.287 GB | 2.245 GB |
| Nsight Compute DRAM writes | 5.294 GB | 1.337 GB |
| Nsight Compute total DRAM traffic | 7.581 GB | 3.582 GB |
| Issued global store sectors | 167.27 million | 74.34 million |
| Executed FP32 FMA thread instructions | 15.61 billion | 18.50 billion |

The 52.8% DRAM reduction came almost entirely from writes. The fused volume kernel's machine code uses `SHFL.IDX` and has zero shared-memory allocation and 40 registers per thread. Both versions recorded zero local load/store sectors and zero tensor instructions. Nsight Systems captured one update per variant in job 11434. Nsight Compute profiled a separate full update per variant in job 11442 on the same physical GPU. [XL counters](counters-summary.csv) · [Control trace stages](columnruns-XL-trace-stages.csv) · [Fused trace stages](fused-XL-trace-stages.csv) · [Native instructions](assembly/_volume.sass) · [Compiled resource use](assembly/resource-usage.txt)

The two-stage control schedules groups of four direction–basis rows independently of flux. It can group rows across directions and fill 128 cell–quantity positions per stiffness program. Fusion must hold the same four basis rows across all three directions to finish each output inside one program. On the official mask, this grouping raises the modeled field-load count from 1,461 to 1,851 per cell–quantity position across all direction–basis rows (26.7%). These are logical loads, and cache hits can absorb them. The five idle lanes in each fused warp still execute stiffness FMAs on masked input values. Their instruction cost accounts for the 18.5% increase in the measured FMA count. Fusion also introduces a register exchange for flux. The experiment measures the combined effect of these changes. It does not isolate the runtime cost of any one mechanism.

For this workload, keeping separate stiffness and flux mappings is faster even with externally visible scratch traffic. Triton expressed an accurate register-resident update and lowered it to the intended hardware instructions. The programmer still chose how to assign output ownership, group rows, and exchange quantities. The result gives a concrete reason to keep the existing two-stage implementation for XL ordinary calls.
