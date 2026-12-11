# SeisSol FP32 sparse comparison

Skipping zeros in stiffness alone gave the shortest validated whole-call time in both rounds. Compared with the original team port, the winning implementation was 4.13–4.16× faster. Extending zero skipping to flux made the call 16–18% slower than the winner. This is an exploratory result for the M workload.

![Whole-call GPU medians by round with bootstrap intervals](runtime.png)

| Whole-call GPU time in ms | Round 1 median [95% CI] | Round 2 median [95% CI] |
| --- | --- | --- |
| Original | 8.888 [8.884, 8.901] | 8.909 [8.904, 8.931] |
| Sparse stiffness | 2.138 [2.126, 2.176] | 2.160 [2.146, 2.170] |
| Sparse stiffness and flux | 2.524 [2.493, 2.558] | 2.513 [2.497, 2.542] |

The official FP32 fields were 16,384 × 84 × 9 on one RTX 5060 Ti. Each implementation passed all 26 NumPy checks (including FP64, strides, changed sparsity and repeated in-place updates) and the compiled-reference checks for all timed runs. All six implementation hashes recorded by the harness matched the frozen files in `sources/`. Each round used one warmup and 20 retained calls, with order reversed in round two and input seed 0. Variant selection used the mean of the two device medians. Transfers and compilation preceded timing. Scratch allocation, GPU index preparation and both compute stages fell inside the ordinary call. These GPU-event timings are separate from synchronized host timings. Per-round percentile bootstrap intervals use 9,999 resamples, seed 0, with all samples retained. [Host and device statistics including variance](whole-summary.csv) · [Raw ledger](ledger.db)

## How the winner executed

| Stage | Isolated median ms, rounds 1 / 2 | DRAM read / write, MiB | Nsight DRAM throughput, % of sustained peak |
| --- | ---: | ---: | ---: |
| Find nonzero stiffness coefficients | 0.052 / 0.050 | 0.084 / 0.000 | 9.38 |
| Apply stiffness | 1.245 / 1.231 | 32.46 / 130.11 | 31.10 |
| Apply dense flux and update output | 0.678 / 0.676 | 189.03 / 49.30 | 92.62 |

Each stage was timed with its actual launch arguments, preallocated buffers, one warmup and 20 retained calls per round using the framework timer. Stage medians exclude allocation and should not be added to reconstruct the full call. One first-round stiffness sample took 3.97 ms and is retained. All three kernels compiled with zero spills. Nsight counters are from one separately profiled warmed call with uncontrolled caches. DRAM writes of zero during the pack launch are consistent with small metadata staying in cache. DRAM traffic counts apply to an entire stage and do not identify which buffer produced each transaction. [Stage samples](stages.json) · [Profiler counters](counters.csv)

The ordinary dense stiffness loop covers 3 × 84 × 84 coefficients. Only 3,920 are nonzero on these inputs. At M, 3,920 × 9 × 16,384 gives 578,027,520 useful products, exactly matching the measured scalar fused multiply-add thread instruction count in stiffness. The optimized variant also changes work assignment and enables fused multiply-add, so the original-to-winner ratio measures their combined effect. Dense flux used 334,430,208 scalar multiplies and 346,816,512 scalar adds. The tensor pipeline executed zero instructions across all three launches. [Stiffness instructions](1_stiffness.sass) · [Flux instructions](2_flux.sass)

With only 24 of 81 nonzero entries per direction, sparse flux saves arithmetic, but also packs extra indices, allocates metadata and changes memory access. The timings establish the net cost of this implementation. The winner's dense flux already reaches 92.62% of sustained peak DRAM throughput in the profile, so reducing arithmetic alone has limited scope there. The 141.75 MiB intermediate is written by stiffness and read by flux, contributing 283.5 MiB of logical buffer traffic. A fused implementation is worth testing against this winner, provided it preserves sparse stiffness work and avoids expensive recomputation. These measurements do not predict a fusion speedup.

## Revisit this run

The [launcher](run.sh), [correctness probe](probe.py), [stage profiler](profile.py), frozen sources and [revision](revision.txt) identify what ran. Job 7394 completed the benchmark. Job 7395 recorded stage samples and machine code, then encountered an unsupported Nsight CLI option. Job 7396 completed the corrected instruction and DRAM counter capture on the same physical GPU. The installed profiler exposes `dram__bytes_op_read.sum` and `dram__bytes_op_write.sum`. Regenerate the PDF, PNG and whole-call statistics from the saved ledger from the repository root:

```bash
PYTHONPATH="$PWD" .venv/bin/python results/seissol-sparse-comparison-20261202/summarize.py results/seissol-sparse-comparison-20261202
```

