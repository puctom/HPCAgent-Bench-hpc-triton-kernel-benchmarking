# SeisSol blocking at L

**Chunks of 2,048 cells cut whole-call GPU time by 5.9–6.2%.** Pairing two stiffness output rows cut it by 1.7–2.4%. Chunks of 1,024 cells increased runtime despite their lower DRAM traffic.

Slurm job 7546 completed on one RTX 5060 Ti in 11 min 1 s. The workload was FP32 at L with 90,762 cells. The second timing round reversed the run order.

| Implementation | Round 1 median [95% CI], ms | Round 2 median [95% CI], ms | DRAM read + write, GiB | GPU launches |
| --- | ---: | ---: | ---: | ---: |
| Version 3 control | 10.207 [10.195, 10.215] | 10.261 [10.254, 10.283] | 2.216 | 3 |
| Two stiffness rows | 10.029 [10.013, 10.046] | 10.014 [10.012, 10.037] | 2.387 | 5 |
| Chunks of 1,024 cells | 13.289 [13.143, 13.329] | 13.980 [13.940, 14.040] | 0.723 | 179 |
| Chunks of 2,048 cells | 9.609 [9.602, 9.624] | 9.626 [9.612, 9.640] | 1.438 | 91 |

## What changed

- **Both chunk sizes cut flux DRAM reads from 1,048 to about 262 MiB.** The remaining traffic is close to one read of Q. The flux stage still issues the same number of load requests, which is consistent with the temporary being served from cache. The smaller chunks also cut stiffness DRAM writes from 784 to 78 MiB. The larger chunks wrote about 806 MiB. The chunks of 1,024 cells issued almost twice as many launches as the chunks of 2,048 and took longer. This experiment did not separately time the cost of dispatch. The counters come from a separate replayed call and its kernel durations have different timing boundaries from the retained whole-call samples.
- **Two-row stiffness reduced stiffness load requests by 22% and load sectors by 31%.** It issued 14% more stiffness FMAs because both accumulators update for each column in the union. The two stiffness launches together read about 352 MiB from DRAM, compared with 177 MiB for the control's single stiffness launch. Register counts held at 40 per thread with zero spills. The isolated stiffness medians summed to about 6.37–6.38 ms versus 6.58–6.80 ms for the control.

All four implementations passed 30 NumPy checks each, including full L FP32 and smaller FP64 cases. All eight harness runs recorded successful compiled-reference validation, including the later-call gate. Each round had one warmup and 20 retained calls. Measured source hashes matched the archive. Two CLI text logs contain a NUL-filled section where the outcome text would appear. The ledger retained their validation status and raw timing samples. The committed benchmark implementation was not changed.

[Timing plot](runtime.pdf) · [Memory plot](memory.pdf) · [Host and GPU intervals and variances](whole-summary.csv) · [Per-launch measurements](profile-summary.csv) · [Raw timing ledger](ledger.db) · [Protocol and reproduction](protocol.md) · [Slurm log](slurm-7546.log)
