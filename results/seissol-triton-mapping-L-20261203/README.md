# Three Triton mappings on SeisSol L

**The 16-cell scratch layout was the only variant to improve whole-update time in both rounds.** It took 6.58–6.78 ms against the matched control’s 7.00–7.01 ms, a 3.1–6.1% reduction. Each comparison used 90,762 FP32 cells with the official order-7 coefficients on the same RTX 5060 Ti.

| Independent change | Round A control → variant | Round B control → variant | Change in whole-update time |
|---|---:|---:|---:|
| Share all overlapping columns within four stiffness rows | 6.994 → 7.999 ms | 6.972 → 7.953 ms | 14.1–14.4% slower |
| Specialize flux for the nine-quantity pattern | 7.008 → 7.339 ms | 7.000 → 7.172 ms | 2.5–4.7% slower |
| Tile the intermediate across 16 cells | 6.999 → 6.780 ms | 7.012 → 6.582 ms | **3.1–6.1% faster** |

Round A ran the control first. Round B reversed the order. All times are unprofiled whole-update GPU medians from the HPCAgent-Bench CLI. [Medians, 95% intervals and variance](whole-summary.csv) · [Raw timed samples](samples.csv)

## What the profiles showed

| Variant | Summed stiffness time | Summed flux time | Total DRAM reads and writes |
|---|---:|---:|---:|
| Current winner | 4.215 ms | 2.034 ms | 1.449 GiB |
| Shared columns | 3.893 ms | 2.047 ms | 1.449 GiB |
| Fixed-pattern flux | 4.194 ms | 1.577 ms | 1.454 GiB |
| Tiled scratch | 3.672 ms | 2.126 ms | 1.445 GiB |

- **Shared columns reduced issued stiffness load sectors by 14.9%.** The counter measured the same 3.202 billion executed stiffness FMAs as the control, and register use fell from 48 to 37 per thread with zero measured local-memory sectors. The standalone trace showed a 0.32 ms stiffness saving. The ordinary CLI call remained about 1.0 ms slower in both comparisons.
- **Fixed-pattern flux replaced much of the global read traffic with within-tile gathers.** Global load sectors fell 58.5%, global store sectors rose 33.3%, and the padded mapping issued 77.8% more scalar multiplies. The generated FP32 code uses warp shuffles for the gathers. The standalone flux stage saved 0.46 ms and the ordinary CLI calls were slower in both rounds. [Generated FP32 PTX](tree/cache-triton/5UMZQWTPLLYE7I57VLR3ZYACGWSZCW22BTGQOMGOG3WF2E4AZZ7Q/_flux.ptx)
- **Tiled scratch cut stiffness store sectors nearly in half** from 50.75 million to 25.73 million. Stiffness saved 0.54 ms. Flux issued 11.7% more load sectors and took 0.09 ms longer. Total DRAM traffic shifted by about 0.3%. The strongest measured change was how efficiently stiffness issued stores inside the memory hierarchy.

Nsight Systems covered 20 standalone profiled updates per arm. Within those traces, the median span from the first to last GPU kernel was 6.63 ms for the control, 6.34 ms for shared columns, 6.16 ms for fixed-pattern flux and 6.18 ms for tiled scratch. The first two optimizations sped up these traced spans and lost both unprofiled CLI comparisons. The source of the timing discrepancy remains unresolved. No tensor-pipeline instructions were measured. [Stage times](stage-times.csv) · [Nsight Compute counter totals](counters-summary.csv)

## Validation and artifacts

Each of the four implementations passed 34 NumPy checks, with changed star sparsity tested at the same tensor addresses. All 12 CLI runs passed compiled-reference validation and retained 20 samples each. Job 7759 completed in 10 min 42 s. The L measurements support advancing tiled scratch to an XL comparison. [Protocol and reproduction](protocol.md) · [Timing database](canon.db) · [Ledger](ledger.db) · [Validation counts](status.csv) · [Source checksums](sources.sha256) · [Slurm accounting](slurm-accounting.txt)
