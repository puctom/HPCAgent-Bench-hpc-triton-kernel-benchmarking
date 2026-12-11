# Faster SeisSol graph replay through stiffness input reuse

The previous 2,560-cell winner spent **6.12 ms on stiffness and 2.55 ms on flux** per 90,762-cell FP32 update. Stiffness accounted for about 71% of GPU kernel time. Sharing input loads between pairs of stiffness rows brought the complete resident update down from **8.668 ms to 7.606–7.616 ms** on an RTX 5060 Ti. The reduction repeated with the timing order reversed.

| Measure | Previous winner | Shared stiffness loads |
|---|---:|---:|
| Whole GPU update, round 1 median [95% CI], ms | 8.668 [8.666, 8.674] | 7.606 [7.601, 7.611] |
| Whole GPU update, round 2 median [95% CI], ms | 8.668 [8.666, 8.671] | 7.616 [7.613, 7.622] |
| Synchronized host time, round medians, ms | 8.716–8.718 | 7.656–7.664 |
| Stiffness, traced per-update stage medians, ms | 6.117–6.119 | 5.031–5.032 |
| Flux, traced per-update stage medians, ms | 2.546–2.547 | 2.533–2.534 |
| Coefficient packing, traced per-update stage medians, µs | 1.01–1.02 | 1.38 |

**What changed.** Two stiffness rows often start with the same sequence of live input columns. Previously two programs loaded those field values independently. Now one program loads each shared value once and uses it in both row sums, then processes each row’s remaining live columns independently. The row order comes from the official order-7 pattern. On every update the GPU checks where the *current* patterns first differ, so changed coefficients and arbitrary nonzero patterns still yield the correct sparse sums. Each row retains its summation order. Flux, the three-direction temporary, the tile size, the chunk size and all 73 graph nodes retain their previous roles. The new scratch uses 1,512 additional bytes. [Tested source](sources/reuse.py) · [Baseline source](sources/winner.py) · [Row pairing and work estimates](protocol.md)

## Where the memory traffic went

| Per complete update | Previous winner | Shared stiffness loads |
|---|---:|---:|
| Stiffness global load requests | 203.35 million | 140.75 million |
| Stiffness global load sectors | 892.69 million | 520.41 million |
| Stiffness DRAM read / write, MiB | 176.98 / 784.64 | 176.96 / 786.39 |
| Flux DRAM read / write, MiB | 268.68 / 252.97 | 268.81 / 252.68 |
| Total DRAM read + write including pack, GiB | 1.449 | 1.450 |
| Executed scalar stiffness FMAs | 3,202,232,320 | 3,202,232,320 |
| Executed tensor-pipeline instructions, all stages | 0 | 0 |

**The candidate meets both criteria.** Stiffness issued **30.8% fewer global load requests** and requested **41.7% fewer sectors**. Its GPU stage time fell about **17.7%**, and the whole update took **12.1–12.3% less time** (1.14× speedup). Both stiffness kernels used 40 registers per thread. The global-load counters cover field, coefficients and metadata together. External DRAM traffic stayed around 1.45 GiB. This is consistent with the GPU previously servicing many repeated requests from cache. The new mapping eliminates those requests before they reach the cache. This profile does not isolate a cache level or a specific stall cycle. [Previous counters by stage](winner-traffic.csv) · [Candidate counters by stage](reuse-traffic.csv)

## Validation, timing boundaries and next step

Each arm passed 34 NumPy comparisons at repository tolerances, including FP32 L, FP64 coverage, strided tensors, zero/dense/irregular coefficients, the chunk tail and repeated updates with changed input values and stiffness patterns. All four HPCAgent-Bench CLI processes passed initial and later compiled-reference validation. The matched whole-call samples came from the same physical GPU in job 7601, with one warmup, 20 retained calls in each of two opposite-order rounds, and seed 0. GPU/host timing includes graph dispatch, coefficient packing and the in-place update. H2D refresh, compilation and graph/scratch setup are outside the timed calls. Setup JSONL records include the first eager call with possible JIT/cache costs, the initial upload, scratch allocation, capture and first bound update.

The per-stage Nsight Systems traces cover two processes of 20 replays per implementation. Every replay contained one pack, 36 stiffness and 36 flux nodes. Nsight Compute counters cover one separate warmed update per arm with application replay and uncontrolled caches/clocks. Jobs 7599 and 7601 used different physical RTX 5060 Ti cards on studgpu-node01, with the same driver and software. Small differences in per-stage DRAM byte counts should be interpreted at that resolution. The whole-update comparison was untraced. [Previous stage timing and intervals](winner-stage-times.csv) · [Candidate stage timing and intervals](reuse-stage-times.csv) · [Whole-update plot](runtime.pdf) · [All samples](samples.csv) · [Variance and intervals](whole-summary.csv) · [Protocol and reproduction](protocol.md)

The row-reuse candidate is the new measured L leader for repeated updates on resident buffers. The next comparison is a matched FP32 XL run of the previous winner and this candidate before considering adoption. Performance with other coefficient patterns, at XL and in a full SeisSol timestep remains unmeasured.
