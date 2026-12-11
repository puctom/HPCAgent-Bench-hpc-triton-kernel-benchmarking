# SeisSol cumulative Triton ablation at XL

**The full stack reduced whole-update time from 238.59 to 33.03 ms, a 7.22× speedup using the mean of the two round medians.** The matched rounds measured 7.33× and 7.12×. Sparse stiffness produced the largest step, saving about 79.4% in both rounds. The 16-cell scratch layout slowed both rounds. Column runs recovered time on the tiled layout, with a reverse-round step interval that crossed zero. The full stack was faster than contiguous sparse flux in the forward round and slower in the reverse round.

| Cumulative step | Forward GPU ms | Reverse GPU ms | Time saved vs. prior, forward / reverse |
| --- | ---: | ---: | ---: |
| Original Triton | 238.618 | 238.566 | — / — |
| + Stiffness FMA | 238.225 | 237.977 | +0.16% / +0.25% |
| + Sparse stiffness | 49.112 | 49.112 | +79.38% / +79.36% |
| + Cell chunks and tile tuning | 43.031 | 43.058 | +12.38% / +12.33% |
| + Four-row input reuse | 34.828 | 34.823 | +19.06% / +19.12% |
| + Contiguous sparse flux | 32.970 | 33.320 | +5.33% / +4.32% |
| + 16-cell scratch layout | 33.542 | 33.670 | -1.74% / -1.05% |
| + Consecutive column runs | 32.574 | 33.496 | +2.89% / +0.52% |

Positive percentages are reductions relative to the previous row in the same round. The chunking row combines 2,560-cell chunks and the 128-entry, two-warp tile. The sparse stiffness row includes the per-coefficient-row work mapping. Flux FMA was disabled in every arm, verified from both launch settings and compiler metadata.

Slurm job 10586 completed in 28 min 18 s. All 272 NumPy checks and all 16 repository CLI compiled-reference runs passed. The CLI retained 320 host/device sample pairs. Both rounds used the official FP32 XL preset of 442,500 cells and ran on one RTX 5060 Ti. [Protocol and reproduction](protocol.md) · [Slurm accounting](slurm-accounting.txt) · [Validation status](status.csv) · [Source provenance](sources.tsv)

[Figure PDF](seissol-xl-ablation.pdf) · [Figure PNG](seissol-xl-ablation.png) · [Per-step statistics and 95% intervals](ablation-summary.csv) · [Host and device statistics](whole-summary.csv) · [Raw samples](samples.csv) · [Canon database](canon.db) · [Timing ledger](ledger.db)
