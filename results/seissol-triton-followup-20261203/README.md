# SeisSol Triton follow-up on RTX 5060 Ti

**Keep four-row stiffness at 128 entries and two warps, and add contiguous sparse flux.** The confirmation runs took **31.07–31.10 ms**, **6.0–6.9% less time** than the matched four-row dense-flux control. Eight-row reuse did not reproduce a whole-update speedup. Compacting the scratch was consistently slower.

The starting point was the previous four-row stiffness winner using 2,560-cell chunks. We added sparse flux, screened the four-row launch geometry, tried sharing one input across up to eight stiffness rows, and then compacted empty rows out of the temporary. The size for the whole-update comparisons was XL with 442,500 cells, 84 basis functions, nine quantities and FP32. Timings use ordinary calls, including allocation, packing and dispatch, on GPU-resident inputs.

## Tile screen

| Stiffness entries / warps | L whole-update GPU median | 95% bootstrap interval |
|---|---:|---:|
| 64 / 2 | 7.748 ms | 7.727–7.844 ms |
| **128 / 2** | **7.099 ms** | 7.075–7.147 ms |
| 128 / 4 | 7.792 ms | 7.780–7.816 ms |
| 256 / 2 | 8.066 ms | 8.010–8.282 ms |

The default 128-entry, two-warp stiffness tile won with the four-row and sparse-flux kernels together. The other tiles were screened at 90,762 cells. The XL study retained 128 entries and two warps for the remaining ablations. The four-row dense-flux control at L was 7.395 ms. [All host and GPU medians, confidence intervals and variance](whole-summary.csv)

## Initial XL comparisons

| Change | Control round A | Candidate round A | Control round B | Candidate round B |
|---|---:|---:|---:|---:|
| Sparse flux on four-row stiffness | 33.179 ms | 35.487 ms | 33.249 ms | 31.284 ms |
| Selective eight-row reuse on four-row sparse flux | 31.149 ms | 36.693 ms | 35.198 ms | 31.247 ms |
| Compact empty rows on four-row sparse flux | 32.627 ms | 41.086 ms | 31.252 ms | 40.429 ms |

Round B reversed the order within each comparison. The sparse-flux timings varied by several milliseconds between runs. The bootstrap intervals describe uncertainty within each 20-call run and omit between-run variation. Compaction was 26–29% slower in both matched rounds. [All retained samples](samples.csv)

## Independent XL confirmation

The additional allocation ran on the same physical GPU. It reversed the full order after the first round. The rounded values below are GPU-event medians.

| Variant | Confirmation A | Confirmation B |
|---|---:|---:|
| Four rows + dense flux | 33.363 ms | 33.098 ms |
| **Four rows + sparse flux** | **31.072 ms** | **31.101 ms** |
| Selective eight rows + sparse flux | 37.721 ms | 31.272 ms |

Four-row sparse flux won both confirmation rounds and three of the four directly matched rounds overall. One initial sparse-flux run took 35.49 ms. The cause of the slow runs remains unresolved. Eight-row reuse lost both confirmation rounds, by 0.17 and 6.65 ms. [Intervals and within-run variance](whole-summary.csv) · [GPU state samples](confirmation/gpu-state.csv)

| Variant | XL stiffness | XL flux |
|---|---:|---:|
| Four rows + dense flux | 20.528 ms | 12.032 ms |
| Four rows + sparse flux | 20.607 ms | 9.887 ms |
| Selective eight rows + sparse flux | 19.989 ms | 9.911 ms |

The XL trace attributes about 2.15 ms of the sparse-flux gain to the flux kernel. Eight-row sharing saved about 0.62 ms in the traced stiffness stage. Its whole-update timing varied enough that the saving did not carry through consistently. Compaction was profiled at L. [XL stage medians](stage-times.csv) · [Plot of the matched whole-update measurements](runtime.pdf)

## What changed on the GPU

| Variant | L stiffness | L flux | Stiffness registers per thread | DRAM per L update |
|---|---:|---:|---:|---:|
| Four rows + dense flux | 4.206 ms | 2.472 ms | 48 | 1.451 GiB |
| Four rows + sparse flux | 4.226 ms | 2.032 ms | 48 | 1.449 GiB |
| Selective eight rows + sparse flux | 4.105 ms | 2.038 ms | 72 | 1.449 GiB |
| Four rows + sparse flux + compact temporary | 3.955 ms | 2.348 ms | 56 | 1.334 GiB |

- **Sparse flux** cut the measured flux-stage multiplications from 1.853 billion to 0.618 billion and load sectors from 381.7 million to 207.6 million. Output store sectors held at 8.58 million. The flux stage took 17.8% less GPU kernel time at L.
- **Eight-row sharing** reused inputs across 26 selected pairs of four-row groups. Stiffness load sectors fell 14.6%, and the stage improved by 2.9% at L. Register use rose by 50%, while measured local-memory activity stayed at zero. The added registers can reduce occupancy. The stage-time and counter results alone do not quantify occupancy.
- **Compaction** removed writes for the 36 entirely zero directional stiffness rows. Stiffness store sectors fell by 14.3% and whole-update DRAM bytes by 7.9% at L. Stiffness ran 0.27 ms faster, and flux ran 0.32 ms slower. The compact representation requires per-direction stride and row lookups in flux, which issued 13.8% more global load requests despite slightly fewer load sectors. The scratch allocation retains capacity for dense inputs.
- The stiffness FMA count remained 3.202 billion across the L variants, and the profiler recorded zero tensor-pipeline instructions. These experiments change operand reuse, skipped work and indexing on the scalar path.

[Stage times](stage-times.csv) · [Raw counter totals](counters-summary.csv) · [Sources and checksums](sources.sha256)

## Validation and reproduction

Each timed arm passed 34 checks against NumPy for each tested preset, covering the official FP32 workload and smaller FP64, dense, irregular, zero, strided, changed-input, repeated-update and tail cases. The existing HPCAgent-Bench CLI validated all 23 runs against the compiled reference, with 460 retained paired host and GPU samples. Device event medians and percentile bootstrap intervals use 20 retained calls per round, one warmup, 9,999 bootstrap resamples and seed 0. Jobs 7731 and 7741 completed in 24 min 31 s and 7 min 31 s. Nsight Compute counters are from a separate L update and Nsight Systems stage medians come from 20 profiled updates. [Protocol and source generation](protocol.md) · [Validation and sample counts](status.csv) · [Slurm accounting](slurm-accounting.txt)
