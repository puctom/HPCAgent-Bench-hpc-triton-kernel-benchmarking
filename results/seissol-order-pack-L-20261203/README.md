# SeisSol contraction order and packed stiffness at L

Slurm job 7545 completed on the RTX 5060 Ti in 5 min 33 s. On the official L FP32 workload (90,762 cells), 56-row flux-first saved 1.67 ms over 84-row flux-first, but the version 3 control finished about 5.8 ms sooner. Packing stiffness values produced a 0.056 ms gain over the control in the first round and 0.006 ms in the reverse-order round.

| Implementation | Round 1 GPU median [95% CI], ms | Round 2 GPU median [95% CI], ms | Profiled read + write, GiB |
| --- | ---: | ---: | ---: |
| Version 3 control | 10.256 [10.242, 10.264] | 10.201 [10.188, 10.216] | 2.209 |
| Flux first, 84 rows | 17.690 [17.677, 17.700] | 17.693 [17.683, 17.706] | 2.548 |
| Flux first, 56 rows | 16.020 [15.997, 16.040] | 16.025 [16.001, 16.040] | 2.035 |
| Packed stiffness values | 10.200 [10.186, 10.213] | 10.194 [10.192, 10.200] | 2.208 |

Flux time fell from 4.35–4.36 ms to 2.94–2.97 ms when dropping unused rows. Sparse stiffness on the compact flux result took 12.71–12.72 ms, versus 6.68–6.82 ms for stiffness in the control. The profiled stiffness stage read 785 MiB from DRAM versus 177 MiB in the control, with identical issued stiffness FMA counts (3.20 billion). Its input now includes three directional flux results and it also reads Q, sums across directions, and writes Q. The counters reflect all those changes together. The 56-row implementation includes checking the unused coefficient columns and reading one scalar back to choose the actual temporary size.

Packing values left whole-call DRAM traffic almost identical. Its round-by-round median gains were 0.54% and 0.06%. The second-round bootstrap intervals overlap. These runs give little performance reason to replace version 3.

All four implementations passed 30 NumPy checks each, including full L FP32 and small FP64 cases. All eight harness runs passed the initial and later-call compiled-reference checks. Each round used one warmup and 20 retained calls per implementation. The analysis verified the measured implementation hashes against the archived sources. The per-round intervals describe within-run sampling variability. Each traffic figure is from a single separate warmed profile.

[Runtime plot](runtime.pdf) · [Memory traffic plot](memory.pdf) · [Whole-call intervals and variances](whole-summary.csv) · [Stage timing and hardware counters](profile-summary.csv) · [Raw timing ledger](ledger.db) · [Measured sources](sources/) · [Protocol and reproduction](protocol.md) · [Slurm log](slurm-7545.log)
