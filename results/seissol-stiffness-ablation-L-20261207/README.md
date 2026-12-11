# Four Triton stiffness experiments at L

**Skipping empty matrix tiles roughly halved compensated GEMM time. The sparse FP32 control still completed the update sooner than either tensor-core candidate.** These are ordinary HPCAgent-Bench GPU-event medians for 90,762 FP32 cells on the same RTX 5060 Ti. Round two reversed the order.

| Variant | Round 1 median [95% CI], ms | Round 2 median [95% CI], ms |
| --- | ---: | ---: |
| Tiled-scratch sparse FP32 | 7.370 [7.324, 7.473] | 7.255 [7.162, 7.338] |
| Dense compensated GEMM | 20.685 [20.670, 20.699] | 20.710 [20.705, 20.719] |
| Block-sparse compensated GEMM | 9.790 [9.776, 9.807] | 9.780 [9.774, 9.793] |
| Hybrid stiffness | 10.253 [10.199, 10.296] | 9.567 [9.498, 9.685] |
| Unrolled column runs | 7.340 [7.322, 7.389] | 7.734 [7.640, 7.801] |
| Rolled column runs | 7.330 [7.296, 7.471] | 7.198 [7.143, 7.350] |
| Short-row specialization | 7.568 [7.533, 7.610] | 6.801 [6.791, 6.820] |

## Interpretation of ordinary-call timings

- **Block-sparse GEMM was 2.11–2.12× faster than dense GEMM and 32.8–34.8% slower than sparse FP32.** The device classifies the current stiffness coefficients each update. It evaluates 30 occupied tiles in place of all 54 and retains full compensation, scratch layout and flux.
- **The hybrid was 31.9–39.1% slower than sparse FP32.** It uses compensated tensor cores for the four stiffness tiles that are at least half full and scalar FP32 for the remaining live coefficients. The two paths accumulate into the same tiled scratch in separate launches. The four selected tiles contain 31.6% of the live coefficients.
- **The first roll versus unroll comparison changed the Triton GPU IR and left the same branch structure in the final PTX.** Whole-update timings were essentially tied in round one and favored the source-level rolled version by 6.9% in round two. The PTX has 32 branch instructions and 17 backward edges for each full-chunk implementation, with the same branch targets in the same order. The profiler measured 35.06M executed stiffness branch instructions per update in both variants. The source-level rolled version also used 56 versus 44 registers per thread and took 4.17 versus 3.91 ms in the stiffness trace. The follow-up uses a runtime trip count to preserve the intended comparison.
- **Short-row specialization was 2.7% slower in round one and 6.3% faster in round two.** The specialization retains four-row and pair sharing and checks the longest row before using bounded unrolled loops. The divergent results leave its performance benefit unsettled.

All seven variants passed 34 NumPy checks each. The CLI validated all 14 timed runs against the compiled reference, with 20 retained device and host samples per run after one warmup. [Protocol](protocol.md) · [Timing intervals and variance](whole-summary.csv) · [Raw samples](samples.csv) · [Canon](canon.db) · [Ledger](ledger.db) · [Compiled-code provenance](assembly/cache-keys.tsv)

## What the GPU profiles showed

| Variant | Traced stiffness, ms | Tensor-pipeline instructions per update | Whole-update DRAM, GiB |
| --- | ---: | ---: | ---: |
| Tiled-scratch sparse FP32 | 3.679 | 0 | 1.445 |
| Dense compensated GEMM | 17.727 | 132,331,968 | 1.734 |
| Block-sparse compensated GEMM | 6.790 | 73,517,760 | 1.605 |
| Hybrid stiffness | 4.001 scalar + 1.527 tensor | 9,802,368 | 1.602 |
| Short-row specialization | 3.905 | 0 | 1.445 |

Skipping 24 empty tiles cut tensor instructions by 44.4%. The block-sparse arm still evaluates approximately 3.92× as many stiffness products as the live-entry loop before compensation. The measured counter counts issued tensor instructions across warps, and the product estimate counts arithmetic over dense tiles. Native disassembly contains `HMMA.1688.F32.TF32` for all three tensor arms. [Block-sparse machine code](assembly/blockgemm.sass) · [Hybrid machine code](assembly/hybrid.sass)

The hybrid lowered executed scalar stiffness FMAs from 3.20B to 2.19B. The residual stiffness pass nevertheless took 4.00 ms, up from 3.68 ms in the full scalar control. Its scalar load sectors grew from 371.74M to 386.56M while scalar store sectors stayed at 25.73M. The extra tensor pass took 1.53 ms and issued 6.53M additional store sectors as it added the dense contribution to scratch. This split gave up some of the scalar traversal's memory efficiency and increased measured DRAM traffic by about 11%. The classification launch itself took under one microsecond in the trace.

Short-row specialization kept the same FMA count and issued 61.5% more branch instructions in stiffness. Its traced stiffness time rose 6.2% and its ordinary timing changed direction between rounds. Global DRAM traffic moved by less than 0.1%. Selection covers 21 of the 63 groups but only 4.7% of the known live coefficients, including groups with zero work. [Counter totals](counters-summary.csv) · [Stage times](stage-times.csv) · [Round 1 CLI plot](speedup-r1.pdf) · [Round 2 CLI plot](speedup-r2.pdf)

## Follow-up with a runtime loop bound

Both variants store the same four-element run length in their index metadata. The dynamic version takes its loop bound from that field. The fixed version uses explicit compile-time unrolling. The full-chunk PTX now differs in control flow. The dynamic version has 42 branches with 21 backward edges, versus 32 and 17 for the fixed version.

| Variant | Round 1 median [95% CI], ms | Round 2 median [95% CI], ms |
| --- | ---: | ---: |
| Fixed unroll | 7.300 [7.240, 7.358] | 6.955 [6.931, 7.000] |
| Runtime-bound loop | 7.315 [7.299, 7.333] | 7.356 [7.333, 7.386] |

Fixed unrolling saved 0.2% and 5.4% in the two rounds. The first round's intervals overlap. Both variants passed all 34 NumPy checks and all four CLI runs passed compiled-reference validation. These timings compare the loop forms on a second RTX 5060 Ti within this study. [Follow-up intervals and variance](runlength-retry/whole-summary.csv) · [Raw samples](runlength-retry/samples.csv) · [Matched PTX and SASS provenance](runlength-retry/assembly/cache-keys.tsv)

With fixed unrolling, the stiffness kernel executed 675.1M warp instructions instead of 846.8M, and 35.06M branch instructions instead of 42.17M. The emitted FP32 FMA count and global load and store sector counts were identical. Traced stiffness took 3.99 ms with fixed unrolling and 4.45 ms with the runtime-bound loop. That isolates a loop and addressing cost at the stage level, with a smaller and more variable effect on the whole update. [Follow-up counters](runlength-retry/counters-summary.csv) · [Stage times](runlength-retry/stage-times.csv) · [Follow-up CLI plot](runlength-retry/speedup-r2.pdf)

The first follow-up allocation (9042) hit a compile error from declaring a constexpr inside an unrolled packing loop. The corrected job (9043) saved all four validated timings before a missing staged profiling script interrupted postprocessing. Job 9052 recovered both profiles on the same physical GPU using the exact measured sources. In total, 18 CLI runs passed validation and retained 360 paired samples. [Slurm accounting](slurm-accounting.txt)
