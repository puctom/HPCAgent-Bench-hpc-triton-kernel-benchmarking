# Three Triton stiffness experiments on SeisSol L

**Column runs saved about 1% in the independent confirmation.** Input packing made the update slower, and the initial two-tile ordering gains did not reproduce.

Each candidate starts from the 16-cell tiled-scratch winner. The measurements use ordinary HPCAgent-Bench calls on the official L workload of 90,762 FP32 cells. Each pair of implementations runs twice in reversed order with 20 retained calls per run. The protocol records the source revision, correctness gates, timings, and separate profiler measurements. [Protocol](protocol.md)

## 1. Encode runs of consecutive stiffness columns

| Round | Tiled-scratch control median [95% CI] | Column runs median [95% CI] | Change |
| --- | ---: | ---: | ---: |
| Control first | 7.931 [7.821, 8.037] ms | 7.315 [7.274, 7.358] ms | 7.8% faster |
| Column runs first | 7.431 [7.378, 7.463] ms | 7.194 [7.126, 7.257] ms | 3.2% faster |

On the order-7 fixture, encoding 185 runs of four reduces 1,461 index visits to 906 per complete traversal. The measurements show a smaller reduction in aggregate stiffness load requests, from 114.82 million to 111.44 million. Stiffness issued 3.202 billion FMAs for either implementation, and its register count dropped from 48 to 44. The profile measured no tensor-pipeline instructions.

The standalone trace showed stiffness taking 3.995 ms with column runs and 3.738 ms in the control. Flux varied by about 0.002 ms and total DRAM traffic changed by less than 0.2%. The span from the first to last GPU kernel also rose, from 6.284 to 6.553 ms. The traces leave the cause of the initial whole-update timing gain unresolved. The 0.50 ms difference between the two control rounds also warrants an independent timing confirmation before adoption.

The four timed runs each passed compiled-reference validation. Both arms passed 34 NumPy checks. Job 8933 saved every timing before the Slurm spool path prevented it from sourcing the profiling script. Job 8935 recovered both profiles on another physical RTX 5060 Ti, with control and candidate on the same card within that job. [CLI timing and variance](runs/whole-summary.csv) · [Raw samples](runs/samples.csv) · [Canon](runs/canon.db) · [Ledger](runs/ledger.db) · [Stage traces](runs/stage-times.csv) · [Hardware counters](runs/counters-summary.csv) · [CLI round 1 plot](runs/speedup-r1.pdf) · [CLI round 2 plot](runs/speedup-r2.pdf)

## 2. Pack I once per cell chunk

| Round | Tiled-scratch control median [95% CI] | Input pack median [95% CI] | Change |
| --- | ---: | ---: | ---: |
| Control first | 7.758 [7.721, 7.791] ms | 9.590 [9.559, 9.676] ms | 23.6% slower |
| Input pack first | 7.864 [7.804, 7.907] ms | 9.388 [9.327, 9.460] ms | 19.4% slower |

The packed layout reduced traced stiffness time from 3.737 to 3.464 ms and register use from 48 to 40 per thread. The extra pack cost 0.966 ms and traced flux rose from 2.153 to 2.265 ms. Total DRAM traffic rose from about 1.45 to 1.72 GiB. The pack moved much of the input-read bandwidth into its own stage. DRAM reads attributed to stiffness alone fell from 186 to 9 MB, while its issued global load sectors rose by 1.2%. The program still performs the same number of sparse FMAs.

The 0.27 ms stiffness saving falls short of the packing cost. This candidate packs all 84 basis columns and includes the launch and allocation in the CLI time. We retained the original layout for the scheduling ablation. Both arms passed 34 NumPy checks and four CLI measurements passed compiled-reference validation. Slurm job 8940 completed in 5 min 34 s. [CLI timing and variance](inputpack/whole-summary.csv) · [Raw samples](inputpack/samples.csv) · [Canon](inputpack/canon.db) · [Ledger](inputpack/ledger.db) · [Stage traces](inputpack/stage-times.csv) · [Hardware counters](inputpack/counters-summary.csv) · [CLI round 1 plot](inputpack/speedup-r1.pdf) · [CLI round 2 plot](inputpack/speedup-r2.pdf)

## 3. Interleave two cell tiles per row group

| Round | Tiled-scratch control median [95% CI] | Two-tile order median [95% CI] | Change |
| --- | ---: | ---: | ---: |
| Control first | 7.697 [7.643, 7.727] ms | 7.321 [7.249, 7.343] ms | 4.9% faster |
| Two-tile order first | 7.598 [7.549, 7.635] ms | 7.382 [7.267, 7.418] ms | 2.8% faster |

The change preserved the scalar FMA count and issued global load and store sector counts. Stiffness read about 186 MB from DRAM in both profiles. Its L2 sector hit fraction moved from 96.08% to 96.57% because hits rose while misses stayed at about 6.15 million. These counters cover all L2 sector lookups attributed to stiffness. They leave the hypothesized reduction in L2 misses unsupported.

The trace showed stiffness *slowing* from 3.736 to 4.109 ms, with register use falling from 48 to 40. Both the standalone profiles and the ordinary-call timing pairs used the same physical GPU in job 8950. Two-tile order passed all 34 NumPy checks, including partial tiles, and both CLI rounds passed compiled-reference validation. Job 8950 completed in 5 min 27 s. [CLI timing and variance](grouped/whole-summary.csv) · [Raw samples](grouped/samples.csv) · [Canon](grouped/canon.db) · [Ledger](grouped/ledger.db) · [Stage traces](grouped/stage-times.csv) · [Hardware counters](grouped/counters-summary.csv) · [CLI round 1 plot](grouped/speedup-r1.pdf) · [CLI round 2 plot](grouped/speedup-r2.pdf)

## Independent confirmation

| Round | Tiled scratch | Column runs | Two-tile order |
| --- | ---: | ---: | ---: |
| Control first | 7.355 [7.322, 7.468] ms | 7.277 [7.228, 7.317] ms | 7.401 [7.345, 7.445] ms |
| Control last | 7.434 [7.393, 7.495] ms | 7.374 [7.351, 7.413] ms | 7.393 [7.367, 7.485] ms |

Column runs saved 1.1% and 0.8%. The second round's intervals overlap. The grouped order was 0.6% slower and 0.6% faster, with overlapping intervals in both rounds. The confirmation used a third physical card of the same model and kept all three variants on that card within the allocation. All six compiled-reference checks succeeded, for 18 validated CLI runs and 360 paired host and GPU timings across the study. Job 8956 completed in 2 min 53 s. [Confirmation intervals and variance](confirmation/whole-summary.csv) · [CLI round 1 plot](confirmation/speedup-r1.pdf) · [CLI round 2 plot](confirmation/speedup-r2.pdf) · [Raw samples](confirmation/samples.csv) · [Canon](confirmation/canon.db) · [Ledger](confirmation/ledger.db) · [Slurm accounting](slurm-accounting.txt)

Column runs are the strongest candidate from this study, with four favorable whole-update medians and a small effect in confirmation. The traced stiffness slowdown leaves the mechanism for the timing gain unresolved. Input packing shows that paying for a full transpose each update can outweigh faster stiffness access. Program ordering alone produced little change in L2 misses or external memory traffic and no repeatable whole-update gain. A decision to stack column runs would benefit from a matched XL comparison against the established XL winner and the L tiled-scratch control.
