# Three ordinary-call Triton ablations for SeisSol

**Four-row stiffness sharing was the fastest tested change at XL.** It took **33.35–33.41 ms**, an **8.5–8.7% reduction** versus the ordinary two-row implementation. Contiguous sparse flux independently saved **5.6%**. The small two-row tile and warp sweep kept the existing tile.

Each XL update used one RTX 5060 Ti, 442,500 cells, FP32, official order-7 coefficients and 2,560-cell chunks. These are whole-update GPU event medians with 95% bootstrap intervals. Ordinary calls include scratch allocation, preparation and dispatch.

| XL ordinary call | Round 1 median [95% CI], ms | Round 2 median [95% CI], ms |
|---|---:|---:|
| Two-row baseline, 128 entries and two warps | 36.497 [36.489, 36.512] | 36.532 [36.512, 36.550] |
| **Four-row stiffness** | **33.409 [33.400, 33.460]** | **33.354 [33.345, 33.369]** |
| Two-row stiffness with contiguous sparse flux | 34.436 [34.418, 34.510] | 34.472 [34.451, 34.495] |

[XL plot](runtime.pdf) · [All GPU and host medians, intervals and variances](whole-summary.csv) · [Raw timings](samples.csv)

## 1. Four-row stiffness sharing

The pack kernel checks which live columns occur in the same order at the beginning of all four rows. Stiffness loads each of those input vectors once, uses it in all four accumulators, then continues with the shared portion of each pair and the remaining terms in each row. The model counts 2,159 versus 1,461 field-vector loads across all stiffness rows for one full tile of 128 cell–quantity entries using the order-7 fixture. Actual metadata is rebuilt from the supplied coefficients. Each row preserves its summation order.

At L, summed stiffness kernel time fell from **4.895 to 4.237 ms** (13.5%). Register use rose from **40 to 48 registers per thread**. Flux time was about **2.48 ms** on both arms. The same change saved **3.09–3.18 ms** per ordinary XL update. [Four-row source](sources/four.py) · [Stage durations and register counts](stage-times.csv)

## 2. Tile and warp sweep

Across 64, 128 and 256 cell–quantity entries and two or four warps, **128 entries and two warps** remained best for two-row stiffness. The closest configuration, 256 entries and two warps, took **8.200 ms versus 7.956 ms** in the L screen. The selected tile is the XL baseline above. [All six tile results](l-screen.md)

## 3. Contiguous sparse flux

The flux kernel packs each output quantity's live terms and retains the dense output layout. On the official pattern this evaluates at most nine loop slots per output across the three directions, down from 27. The extra pack kernel and its scratch are included in the ordinary-call timings. At L, flux stage time fell from **2.480 to 2.037 ms** (17.9%) and used **48 instead of 40 registers per thread**. Stiffness stage time held at about **4.90 ms**. The same change saved **2.06 ms** per ordinary XL update. [Sparse flux source](sources/sparseflux.py) · [Stage durations and register counts](stage-times.csv)

## What the hardware counters showed at L

| Metric per update | Two-row baseline | Four-row stiffness | Contiguous sparse flux |
|---|---:|---:|---:|
| Stiffness global load requests | 140.75 M | **114.82 M** | 140.75 M |
| Stiffness global load sectors | 520.41 M | **371.74 M** | 520.41 M |
| Stiffness scalar FMAs | 3.202 B | 3.202 B | 3.202 B |
| Flux scalar multiplies | 1.853 B | 1.853 B | **0.618 B** |
| Flux global load sectors | 381.68 M | 381.68 M | **207.64 M** |
| Flux global store sectors | 8.577 M | 8.577 M | 8.577 M |

Four-row sharing cut measured stiffness load requests by **18.4%** and sectors by **28.6%** while retaining the same arithmetic. Sparse flux cut measured multiplies by two-thirds and load sectors by **45.6%**. Its flux kernel issued exactly the same number of output store sectors as the dense control. That resolves the store penalty seen in the earlier sparse-flux mapping. Across all three arms DRAM traffic stayed near **1.45 GiB per L update**, local load/store sector counts were zero, and the profiler counted zero tensor-pipeline instructions. The measured savings here are in work and requests issued near the cores. [Counter totals](counters-summary.csv) · [Earlier sparse-flux comparison](../seissol-five-way-L-20261202/README.md)

## Validation and artifacts

All eight L screen arms and all three XL arms passed 34 NumPy cases apiece, including smaller FP64, strided, zero, dense, irregular, repeated-update and chunk-tail cases. All 14 HPCAgent-Bench CLI runs validated against the compiled reference. The ledger contains 280 paired host/GPU samples with source hashes. XL ran in reverse order in round two. Three text logs have NUL-filled sections, and their validation status and samples are intact in the ledger.

Whole-update timing and Nsight Systems traces came from the same physical RTX 5060 Ti in Slurm job 7724, which completed in 15 min 37 s. The first Nsight Compute launcher picked an AArch64 binary on the x86 node. Job 7727 recovered all requested counters on a second RTX 5060 Ti using the same software and workload. All counter comparisons use that same second card. The counter pass and traces use L for diagnosis. Timed XL inputs were already GPU-resident and the harness placed upload, refresh and compilation outside the measured bracket. [Validation status](status.csv) · [Raw ledger](ledger.db) · [Timing and trace accounting](slurm-accounting.txt) · [Counter accounting](counters-accounting.txt) · [Protocol and reproduction](protocol.md)
