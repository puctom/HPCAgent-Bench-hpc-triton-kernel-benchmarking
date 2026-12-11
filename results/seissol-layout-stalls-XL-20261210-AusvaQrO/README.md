# SeisSol on the RTX 5060 Ti

Sparse traversal brought the order-seven FP32 volume update from 233.23 to 33.15 ms at XL. The two stages have different limits. The baseline spends 93% of its GPU kernel time in stiffness, where warps wait for load results at low DRAM throughput. Its shorter flux stage comes close to saturating DRAM. In the optimized update, stiffness still shows frequent load-dependency stalls. [One-page hardware summary](hardware-summary.pdf) · [Vector roofline](roofline.pdf)

![Executed scalar FP32 throughput versus executed FP32 FLOPs per measured DRAM byte for both XL implementations.](roofline.png)

## Reading the two points

| FP32, 442,500 cells | GPU time (ms) | Executed GFLOP | DRAM read + write (GB) | FLOP/B | TFLOP/s | Effective GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original dense | 233.23 | 187.002 | 9.414 + 5.354 | 12.663 | 0.802 | 63.3 |
| Optimized sparse (column runs) | 33.15 | 37.245 | 2.288 + 5.293 | 4.913 | 1.124 | 228.7 |

Each point counts executed native FP32 thread operations with the predicate on. An add or multiply counts once and a fused multiply-add counts twice. The totals include products with zero coefficients and the final addition to Q. Both arms recorded zero tensor-pipeline instructions. The denominators use measured DRAM bytes and unprofiled whole-call GPU-event time. The roof assumes 4,608 FP32 lanes × two operations × 2.57 GHz ≈ 23.7 TFLOP/s, and 448 GB/s from 28 Gbit/s per pin across 128 bits. These nominal ceilings intersect at 52.9 FLOP/B. [Counter totals and round statistics](roofline.csv) · [Plot script](roofline.py) · [Native instruction inventory](native-opcodes.tsv) · [NVIDIA compute specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/) · [Memory specifications](https://www.pny.com/en-eu/geforce-rtx-5060-ti-16gb-models)

The sparse point moves left because work fell by a factor of 5.02 while DRAM traffic fell by a factor of 1.95. It moves up because executed throughput rose by a factor of 1.40. Together the reduction in work and rise in throughput account for the 7.04× speedup. At their respective intensities, the whole calls reach 14.1% and 51.0% of the nominal bandwidth line. To identify what limits progress inside each call, we examined each stage separately. [Paired run intervals](ratio-intervals.csv)

## Where the warps wait

| Implementation and stage | Whole-XL kernel trace (ms) | DRAM throughput (% of profiler sustained peak) | Eligible warps per scheduler cycle | Scheduler issue active (%) |
| --- | ---: | ---: | ---: | ---: |
| Dense stiffness | 216.74 | 8.4 | 0.41 | 26.5 |
| Dense flux | 16.37 | 92.7 | 0.62 | 31.7 |
| Sparse stiffness | 19.56 | 50.6 | 1.10 | 47.2 |
| Sparse flux | 10.55 | 61.2 | 2.62 | 59.0 |

**Dense stiffness.** Each lane accumulates an output and traverses all 84 input basis indices. Two global load instructions supply the operands of the hot native multiply. Of 14.79 million sampled long-scoreboard stalls on non-issued warps, 14.31 million (96.8%) land on that multiply. A long-scoreboard stall means the warp needs a result from an earlier memory operation. The stage had 11.91 active warps per scheduler but only 0.41 eligible to issue on an average active cycle. Most L1 sectors hit (97.7%) and DRAM usage was low. Together these measurements identify exposed load-to-use latency. They cannot resolve which of the two operands arrived last or which cache served a particular request. The following flux stage streams the full-batch temporary and reaches 92.7% of sustained peak DRAM throughput. [Dense source](sources/original.py) · [Loads and consuming multiply](original-sass.csv) · [Stage counters](stage-scheduler.csv)

**Sparse stiffness.** The optimized mapping packs the coefficients, visits live columns, shares field loads across four rows, and uses FP32 FFMA. On the sampled chunks, 6,450 of 8,357 non-issued samples in stiffness (77.2%) were long-scoreboard stalls, spread over several FMAs and index-dependent instructions. L2 served 95.2% of the sectors looked up there. In sparse flux, 1,075 of 2,363 non-issued samples (45.5%) were long-scoreboard stalls. The denominators here count sampled non-issued warps. The detailed sparse metrics average the 11th and 12th full chunks inside XL. The timings sum kernels across all 173 chunks. [Optimized source](sources/columnruns.py) · [Sampled instruction sites](stall-sites.csv) · [Whole-XL stage timings and traffic](stage-traffic.csv)

## The controlled scratch-layout test

Only the intermediate address calculation and its tile padding change between these two sparse variants. With nine quantities per cell, lane 9 writing a fixed basis row in the next cell jumps from offset 0 to 756 in cell-major storage. In a 16-cell tile it writes offset 9. Neighboring lanes can now combine more writes. Flux follows a different traversal when it subsequently reads those same values. [Cell-major source](sources/sparseflux.py) · [Tiled source](sources/tiledscratch.py)

| Full-XL measurement | Cell-major scratch | 16-cell tiles |
| --- | ---: | ---: |
| Stiffness FP32 fused multiply-adds | 15,611,760,640 | 15,611,760,640 |
| Stiffness global load sectors | 1,812,378,099 | 1,812,378,099 |
| Stiffness global store sectors | 247,412,814 | 125,448,876 |
| Flux global load sectors | 1,012,301,748 | 1,130,781,816 |
| Stiffness / flux in one kernel trace (ms) | 21.15 / 10.10 | 18.39 / 10.58 |
| Whole call, forward round (ms) | 32.86 | 33.59 |
| Whole call, reverse round (ms) | 31.29 | 31.17 |

Tiling cut stiffness store sectors by 49.3% while raising flux load sectors by 11.7%. These are 32-byte sectors at the L1/global-access interface. Total DRAM bytes changed by less than 0.5%. The intervention verifies the coalescing mechanism. A repeatable end-to-end speedup was absent. The tiled/cell-major time ratio was 1.0223 [1.0184, 1.0259] in forward order and 0.9959 [0.9846, 1.0054] in reverse order. In the two sampled full chunks, tiling raised stiffness eligible warps per scheduler cycle from 0.73 to 1.13 and reduced long-scoreboard warp cycles per issued instruction from 17.58 to 12.58. Flux moved in the other direction on the latter metric, from 6.01 to 7.21, and its L2 throughput rose from 25.6% to 43.8% of sustained peak. The independent single traces localize the tradeoff, and the unprofiled rounds determine its measured whole-call effect. [Stage traffic](stage-traffic.csv) · [Per-round bootstrap intervals](ratio-intervals.csv)

## Precision and programmer effort

The three stiffness matrices have 3,920 live entries out of 21,168. Grouping B cells allows a dense stiffness GEMM of shape (84 × 84) times (84 × 9B). Flattening cells and basis rows then gives a flux GEMM of shape (84B × 9) times (9 × 9) per direction. The change of grouping can require packing or strided loads. Sparse traversal, row sharing, tile ownership and scratch layout were explicit choices. Triton handled lane mapping and instruction selection for the operations expressed. In a separate validated XL comparison, an explicit block-sparse, compensated TF32 dot mapping used native tensor instructions and took 36–40% longer than its matched sparse scalar control. Padding, zeros within occupied tiles and two extra dot products for compensation raise the arithmetic cost. [GEMM shapes, machine code and precision experiments](../../experiments/seissol_tensor_contraction/CASE_STUDY.md) · [XL tensor comparison](../seissol-tensor-comparison-XL-20261209-bab51d01/time-relative-to-scalar.csv)

## Measurement scope

The two roofline points use the same physical 16 GB RTX 5060 Ti, the official XL generator, input seed 0, and two rounds in forward and reverse order. Each round has one explicit warmup and 20 retained GPU-event samples per arm. Each marker divides work by the mean of the two round medians. Its 95% interval resamples the 20 calls within each round (9,999 draws, seed 0). DRAM and operation counts come from one separate whole-update capture per arm. GPU inputs were resident. Per-call temporary allocation, packing and dispatch gaps fall inside the ordinary update bracket. Initial upload, compilation and input refresh precede timing. All four arms passed 34 NumPy checks each, including the full FP32 XL case and smaller FP64 cases. All timed XL runs passed compiled-reference validation. [Protocol](protocol.md) · [Hardware and software environment](slurm-12640.log) · [Baseline comparison ledger](pair-ledger.db) · [Layout samples](samples.csv)

Job 12640 captured both roofline points, all whole-update counters and the dense timeline and stage profile. Nsight wrote the dense report with a new filename suffix and its first export failed. Job 12648 imported the saved report and collected the three sparse stage profiles on a second RTX 5060 Ti on the same node. Both layouts use that second card for their stage diagnostics. Cross-card stage times and sampled chunks are additional evidence with a narrower scope than the whole-call comparison. [Slurm accounting](slurm-accounting.txt) · [Resumed profiling log](resume-12648.log) · [Profiling commands](resume-profile.sh)
