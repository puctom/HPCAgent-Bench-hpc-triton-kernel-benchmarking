# DRAM traffic per call: lower bounds, a per-version model, and the measured traffic

This note collects what we know about the DRAM traffic of the six case-study kernels at XL: where the existing
"useful work" numbers come from and why some of them are not minimums, provable lower bounds per kernel, a model of
each version's own traffic, and how to read the measured numbers next to them. The table at the end is written by
`traffic_bounds.py`; the rest is text. Nothing here changes Yagiz's pipeline: `case_study.db`, `tools/` and
`build_db.py` are only read.

## 1. The `work` table: where the "compulsory bytes" come from

- **Where:** table `work` in `case_study_data/case_study.db` (CSV copy: `case_study_data/csv/work.csv`).
- **Origin:** `case_study_data/tools/work_counts.py` computes it on the CPU from the harness's own XL inputs. It ran
  inside the profile job (Slurm 15222), wrote `raw/profile/15222/work_counts.json`, and `tools/build_db.py` loads
  that file into the table. Both were committed by Yagiz (git author "YavizGuldalf", 13-14 Dec 2026). The column
  `how_counted` of every row names the model and whose it is.
- **Two kinds of byte count:**

| kernel | `io_bytes` (GB) | `compulsory_bytes` (GB) | whose model |
|---|---:|---:|---|
| lavaMD | 0.856 | - | - |
| QE vloc | 2.636 | 2.636 | psi, v, nl, igk_k read once, hpsi read and written once; the FFT grid "stays on chip (perfect cache)" |
| miniFE | 3.336 | 386.976 | Jan's: every SpMV reads the matrix in the given format (int64 columns, fp64 values) |
| SpTRSV | 0.495 | 0.473 | Jan's: row pointer, int64 columns + fp64 values, b read, x written |
| SeisSol | 4.014 | 4.014 | Eliisabet's: I read once, Q read and written once |
| CLOUDSC | 18.653 | - | - |

  `io_bytes` is the same rule for every kernel: every array argument read once (outputs included) and every output
  written once. `compulsory_bytes` is each owner's own model.

**Two of the compulsory models are not minimums:**

- **vloc:** 2.64 GB assumes the whole FFT grid never leaves the chip. At XL a band's grid alone is 18.4 MB and cuFFT
  makes three passes over it per transform, so every real version moves 14-50x more. The gap says more about the
  model than about the versions.
- **miniFE:** the 387 GB charges every SpMV the format the harness hands over: int64 column indices and fp64 values,
  16 B per nonzero. The versions from v4 on convert the format once per call, on the GPU, inside the timed call
  (`versions/minife/v4.py:152`: `cols32 = cols.to(torch.int32)`). The harness gives `cols` as int64 already on the
  GPU; nothing is converted on the CPU. With nnz = 192.1 M:

| | bytes | when |
|---|---:|---|
| cast: read the int64 indices, write an int32 copy | 1.54 + 0.77 = **2.31 GB** (profile: 2.32 GB, 5.8 ms) | once per call |
| saving: 4 instead of 8 bytes per index | 0.77 GB | each of the 103 SpMVs |
| net saving | **76.8 GB** (bound below: 404.8 -> 327.9 GB) | per call |

  v9 casts the values to fp32 the same way (4.6 GB once, then 4 B per value in every SpMV); v10 additionally builds
  the upper half once (about 3.9 GB) and then reads about half the matrix per SpMV. So these versions move less than
  the "compulsory" 387 GB legitimately: they read the input once and pay for the conversion. The 387 GB is the
  traffic of the unconverted format (int64 + fp64, full matrix), not a lower bound of a CG solve on this input.

## 2. Provable lower bounds per kernel (the same for every version)

Real traffic is at least a provable bound B and at most 448 GB/s x time. So a roofline point at
x = useful flops / B can never lie above the DRAM roof, whatever the cache does. Two levels:

- **Unconditional:** holds for any implementation. Every input the result depends on is read once and every output
  written once, minus one L2 (32 MiB) at each end: part of the last-copied input may still be on chip when the call
  starts, and up to 32 MiB of output may still be on chip when it ends. Only what is needed counts: vloc's n used
  plane waves of each band (not the whole lda), SpTRSV without its level schedule (an aid an implementation may
  ignore); lavaMD's fv and SeisSol's Q are accumulated into, so read and written. SeisSol's kDivM is sparse: the
  result does not depend on 28 of the 84 modes of I (all-zero columns in all three directions), and one row of Q is
  never changed (all-zero row), so those are left out; the fused version indeed reads only about 2.25 GB.
- **Not a check of the code:** a bound counts what the RESULT depends on, so every measurement of a correct version
  must be at least as large (up to the 32 MiB L2 terms). A measurement below it means the bound missed a shortcut or
  the measurement lost bytes; the script prints any such version.
- **Conditional:** holds for every implementation that meets a stated condition. Only miniFE gets a stronger one.
  For the other kernels, the data a version re-reads fits in the L2 (a vloc band grid of 18.4 MB, SeisSol's tmp
  chunk of 23 MB), or could be ordered so that it does (lavaMD's neighbour boxes, CLOUDSC's scratch per column), so
  no reasonable condition gives more than the unconditional bound.

| kernel | must read (MB) | must write (MB) | **unconditional (GB)** | **conditional (GB)** | condition |
|---|---:|---:|---:|---:|---|
| lavaMD | 595.3 | 260.5 | **0.789** | 0.789 | - |
| QE vloc | 1,745.3 | 866.1 | **2.544** | 2.544 | - |
| miniFE | 3,246.1 | 115.0 | **3.294** | **128.922** | matrix stored explicitly (fp64) and read by every SpMV (below) |
| SpTRSV | 465.7 | 7.3 | **0.432** | 0.432 | - |
| SeisSol | 2,214.4 | 1,322.2 | **3.469** | 3.469 | - |
| CLOUDSC | 7,114.3 | 5,769.4 | **12.817** | 12.817 | - |

**miniFE's conditional bound.** Unconditionally, CG could get away with reading the matrix once: an implementation
that regenerates the entries from the 27-point stencil instead of storing them never has to read 2.3 GB per
iteration. None of our versions does that. The condition: the matrix is stored explicitly in fp64 and every SpMV
reads it, in the leanest form our fp64 versions use: the upper triangle including the diagonal (v10, 99.6 M
entries), an int32 index (v4 on) and an fp64 value per entry, plus the int64 row offsets: 1,253.2 MB. Between two
SpMVs at most one L2 survives, so each of the 103 SpMVs (2 initial residuals + 101 iterations) reads at least
1,253.2 MB - 32 MiB, plus the unconditional input / output traffic: **128.9 GB per call**. The vectors (57.5 MB
each, bigger than the L2) would add more, but how many a fused iteration must touch depends on the fusion, so they
are left out: the bound stays a bound. v10 measures 225.6 GB (1.75x the bound), v12 208.5 GB (1.62x). With fp32
values, as v9 stores them, the same bound would be 87.9 GB; v9 is mixed precision, so the fp64 bound is the one the
versions are compared to.

The unconditional bound puts every version of a kernel at the same x on a roofline (only the height differs): the
distance to the roof is then how far a version is from what any implementation could reach. For miniFE that target
(14 flop/B, right of the fp64 ridge) needs the matrix-free approach; the conditional bound (0.36 flop/B) is the
target for an implementation that stores the matrix.

## 3. The no-L2 model per version

**Definition** (the same for all kernels): every GPU launch reads each array it uses exactly once from DRAM and
writes each array it produces exactly once. Nothing is reused through the L2 cache, neither inside a launch (no
re-reads) nor between launches (an array two launches use is counted twice). Device-to-device copies
(`.copy_`, `.clone`, which run as memcpy, not as kernels) count as a read plus a write of the copied bytes.

This is not a lower bound: it is the traffic of the version's own launch sequence and data structures with perfect
reuse inside each launch. A version that keeps data in the L2 between launches moves less (vloc's L2 chunks,
SeisSol's blocked tmp); one that re-reads data inside a launch moves more (lavaMD reading every neighbour box again).
Measured / model therefore says what the L2 saved (below 1) or what re-reads cost (above 1).

**How it is computed:** `traffic_bounds.py`, from the code of every version (`case_study_data/versions/`):

- **Array sizes:** the XL inputs. miniFE and SpTRSV rows / nonzeros from the `work` table, vloc's from the benchmark's
  own `initialize()` (lda = 484,786, n = 481,178 used plane waves, 132^3 grid), the others from the benchmark
  manifests. Each kernel's section of the script lists them.
- **Launch counts:** from the code, checked against the kernel-by-kernel Nsight Compute export of every version
  (one row per GPU launch): CG iterations, chunks, FFT passes and per-level launches all match. The precomputations of lavaMD's A, AIT
  and AIT+B are counted per PyTorch operation (each operand read once, the result written once), because PyTorch
  fuses some operations into fewer launches.
- **SpTRSV v0 / v1** launch once per level. Each launch reads only its rows, their row-pointer entries and the x
  entries they depend on. Exact sums over the 2,367 levels come from the real matrix and level schedule:
  `sptrsv_level_stats.py` -> `sptrsv_level_stats.json`.
- **Bytes** are logical bytes (elements x element size), not 32-byte DRAM sectors. A scattered 8-byte read costs a
  32-byte sector in reality, so gathers that miss the L2 make the measured traffic higher than the model.

## 4. Reading the measured numbers

The measured columns are Nsight Compute's DRAM bytes (`dram__bytes_op_read.sum`, `dram__bytes_op_write.sum`) of one
whole timed call, profiled as one range with warm caches: `--replay-mode app-range --cache-control none`
(`jobs/profile_range.sbatch`, job 15463; miniFE v11 / v12 job 15480). In the database these are
`dram_read_bytes_call` / `dram_write_bytes_call`. L2 reuse between kernels, write-backs after a kernel ends and
device-to-device copies are all counted, as in the real run. The kernel-by-kernel profile (jobs 15222, 15479) flushes
the L2 before every kernel; its bytes are kept in the CSV as `cold_read_GB` / `cold_write_GB` for comparison, and its
export still gives the launch counts for the check.

Measured / model, version by version:

- **About 1 where nothing fits in the L2:** every miniFE version (0.99-1.00: the vectors are 57.5 MB, the matrix GBs),
  vloc v1-v3 (29 bands per chunk, 534 MB of grid), SpTRSV v2-v6 (1.01-1.05; the excess is the 32-byte sectors of
  scattered reads). For these the no-L2 model is the traffic.
- **Below 1: the L2 saved traffic between launches.** vloc v0 and v4-v9 (0.37-0.46): a band's 18.4 MB grid stays in
  the L2 between the FFT passes and the multiply. SeisSol blocked to fused (0.63-0.89): the 23 MB tmp chunk stays in
  the L2 between stiffness and flux. SpTRSV v0 / v1 (0.81-0.83): the 7.3 MB x stays in the L2 across the per-level
  launches, so the dependency reads that the model charges to DRAM are hits. SpTRSV v7 (0.90): the tile table.
- **Above 1: re-reads inside a launch.** lavaMD v4 onwards (every box's particles read again by each neighbour box's
  programs: rv is 260 MB, far more than the L2), CLOUDSC's persistent versions (2.6x: each program's scratch slice,
  248 MB in all, written and read again for every tile), SeisSol original (1.23: I read once per direction).
- **Below the unconditional bound** is impossible for correct traffic, and nothing is. The closest is SeisSol fused at
  1.03x the bound: it reads the needed part of I and Q once and writes Q once.

Against the flushed kernel-by-kernel profile: miniFE's reads are the same within 0.5% and its writes 4-5 GB higher
(the late write-backs and the 0.69 GB of copies per call); vloc v7 reads 4.2 instead of 35.6 GB and writes 21.7
instead of 3.7 GB. The roofline (`make_plots.py`) takes its bytes from the warm-cache range profile for this reason.

To update the table after the database is rebuilt:

    python case_study_data/plots/traffic_bounds.py

## 5. Bounds, model and measured traffic per version (GB per call)

<!-- BEGIN TABLE (written by traffic_bounds.py) -->
GB = 10^9 B per call. Lower bounds per kernel (section 2), no-L2 model per version (section 3), measured by Nsight Compute over the whole call with warm caches (section 4).

| kernel | version | name | **unconditional LB** | **conditional LB** | no-L2 model | measured read | measured write | **measured** | measured / model | measured / uncond. LB | measured / cond. LB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lavamd | v0 | plain port | **0.789** | **0.789** | 0.856 | 0.659 | 0.267 | **0.926** | 1.08 | 1.2 | 1.17 |
| lavamd | v4 | GPU tuning | **0.789** | **0.789** | 0.856 | 12.735 | 0.281 | **13.016** | 15.21 | 16.5 | 16.50 |
| lavamd | v9 | table exp | **0.789** | **0.789** | 1.768 | 15.775 | 0.665 | **16.440** | 9.30 | 20.9 | 20.85 |
| lavamd | A | A | **0.789** | **0.789** | 4.503 | 14.172 | 1.774 | **15.946** | 3.54 | 20.2 | 20.22 |
| lavamd | AIT | AIT | **0.789** | **0.789** | 10.233 | 9.006 | 4.180 | **13.186** | 1.29 | 16.7 | 16.72 |
| lavamd | AIT+B | AIT+B | **0.789** | **0.789** | 13.949 | 45.611 | 15.198 | **60.809** | 4.36 | 77.1 | 77.10 |
| lavamd | R6 | R6 | **0.789** | **0.789** | 4.849 | 38.844 | 11.285 | **50.129** | 10.34 | 63.6 | 63.56 |
| lavamd | rodinia-cuda | rodinia-cuda | **0.789** | **0.789** | 0.856 | 0.647 | 0.265 | **0.912** | 1.06 | 1.2 | 1.16 |
| lavamd | hecbench-cuda | hecbench-cuda | **0.789** | **0.789** | 0.856 | 0.647 | 0.265 | **0.913** | 1.07 | 1.2 | 1.16 |
| qe_vloc_psi_k_acc | v0 | plain port | **2.544** | **2.544** | 111.650 | 6.833 | 42.010 | **48.843** | 0.44 | 19.2 | 19.20 |
| qe_vloc_psi_k_acc | v1 | batched bands | **2.544** | **2.544** | 83.107 | 40.339 | 43.271 | **83.610** | 1.01 | 32.9 | 32.86 |
| qe_vloc_psi_k_acc | v2 | pruned FFT | **2.544** | **2.544** | 135.618 | 63.297 | 72.951 | **136.248** | 1.00 | 53.5 | 53.55 |
| qe_vloc_psi_k_acc | v3 | unscaled FFT | **2.544** | **2.544** | 66.548 | 32.080 | 34.995 | **67.075** | 1.01 | 26.4 | 26.36 |
| qe_vloc_psi_k_acc | v4 | L2 chunks | **2.544** | **2.544** | 69.379 | 5.848 | 24.798 | **30.645** | 0.44 | 12.0 | 12.04 |
| qe_vloc_psi_k_acc | xfill | xfill | **2.544** | **2.544** | 70.585 | 8.750 | 24.006 | **32.756** | 0.46 | 12.9 | 12.87 |
| qe_vloc_psi_k_acc | v7 | CuPy cuFFT | **2.544** | **2.544** | 70.232 | 4.247 | 21.666 | **25.912** | 0.37 | 10.2 | 10.18 |
| qe_vloc_psi_k_acc | v8 | fused fill | **2.544** | **2.544** | 70.163 | 6.333 | 21.689 | **28.022** | 0.40 | 11.0 | 11.01 |
| qe_vloc_psi_k_acc | v9 | FFT callback | **2.544** | **2.544** | 58.514 | 6.099 | 15.552 | **21.651** | 0.37 | 8.5 | 8.51 |
| minife | v0 | plain port | **3.294** | **128.922** | 404.748 | 382.305 | 23.878 | **406.183** | 1.00 | 123.3 | 3.15 |
| minife | v1b | warp per row | **3.294** | **128.922** | 404.748 | 381.285 | 23.716 | **405.001** | 1.00 | 123.0 | 3.14 |
| minife | v2b | parallel dot | **3.294** | **128.922** | 404.770 | 379.437 | 23.708 | **403.145** | 1.00 | 122.4 | 3.13 |
| minife | v4 | int32 indices | **3.294** | **128.922** | 327.930 | 301.745 | 24.485 | **326.229** | 0.99 | 99.0 | 2.53 |
| minife | v6 | early fusion | **3.294** | **128.922** | 310.971 | 286.394 | 24.660 | **311.055** | 1.00 | 94.4 | 2.41 |
| minife | v7b | CSR-stream | **3.294** | **128.922** | 327.930 | 301.750 | 24.486 | **326.236** | 0.99 | 99.0 | 2.53 |
| minife | v7 | 8x4 lanes | **3.294** | **128.922** | 327.930 | 301.729 | 24.481 | **326.210** | 0.99 | 99.0 | 2.53 |
| minife | v8 | fusion | **3.294** | **128.922** | 310.971 | 286.378 | 24.657 | **311.035** | 1.00 | 94.4 | 2.41 |
| minife | v9 | fp32 values | **3.294** | **128.922** | 255.441 | 229.867 | 25.697 | **255.564** | 1.00 | 77.6 | 1.98 |
| minife | v10 | symmetric half | **3.294** | **128.922** | 225.137 | 194.007 | 31.605 | **225.612** | 1.00 | 68.5 | 1.75 |
| minife | v11 | FMA lanes | **3.294** | **128.922** | 213.690 | 182.465 | 31.690 | **214.155** | 1.00 | 65.0 | 1.66 |
| minife | v12 | deferred x | **3.294** | **128.922** | 207.997 | 176.780 | 31.690 | **208.470** | 1.00 | 63.3 | 1.62 |
| sptrsv_level | v0 | level launches | **0.432** | **0.432** | 0.628 | 0.506 | 0.014 | **0.519** | 0.83 | 1.2 | 1.20 |
| sptrsv_level | v1 | GPU levels | **0.432** | **0.432** | 0.645 | 0.510 | 0.016 | **0.526** | 0.81 | 1.2 | 1.22 |
| sptrsv_level | v2 | sync-free | **0.432** | **0.432** | 0.488 | 0.489 | 0.018 | **0.508** | 1.04 | 1.2 | 1.17 |
| sptrsv_level | v3 | row blocks | **0.432** | **0.432** | 0.488 | 0.495 | 0.019 | **0.514** | 1.05 | 1.2 | 1.19 |
| sptrsv_level | v4a | NaN marker | **0.432** | **0.432** | 0.488 | 0.483 | 0.017 | **0.500** | 1.03 | 1.2 | 1.16 |
| sptrsv_level | v5 | vector rows | **0.432** | **0.432** | 0.488 | 0.483 | 0.017 | **0.500** | 1.03 | 1.2 | 1.16 |
| sptrsv_level | v6 | grid barrier | **0.432** | **0.432** | 0.488 | 0.484 | 0.011 | **0.494** | 1.01 | 1.1 | 1.14 |
| sptrsv_level | v7 | row tiles | **0.432** | **0.432** | 0.609 | 0.494 | 0.053 | **0.547** | 0.90 | 1.3 | 1.27 |
| seissol_tensor_contraction | original | original | **3.469** | **3.469** | 12.043 | 9.407 | 5.358 | **14.765** | 1.23 | 4.3 | 4.26 |
| seissol_tensor_contraction | sparsestiffness | sparsestiffness | **3.469** | **3.469** | 12.043 | 6.272 | 5.360 | **11.632** | 0.97 | 3.4 | 3.35 |
| seissol_tensor_contraction | blocked | blocked | **3.469** | **3.469** | 12.073 | 2.280 | 5.351 | **7.631** | 0.63 | 2.2 | 2.20 |
| seissol_tensor_contraction | fourrows | fourrows | **3.469** | **3.469** | 12.073 | 2.284 | 5.351 | **7.635** | 0.63 | 2.2 | 2.20 |
| seissol_tensor_contraction | sparseflux | sparseflux | **3.469** | **3.469** | 12.073 | 2.276 | 5.350 | **7.626** | 0.63 | 2.2 | 2.20 |
| seissol_tensor_contraction | columnruns | columnruns | **3.469** | **3.469** | 12.073 | 2.290 | 5.351 | **7.641** | 0.63 | 2.2 | 2.20 |
| seissol_tensor_contraction | densegemm | densegemm | **3.469** | **3.469** | 12.058 | 3.793 | 5.354 | **9.148** | 0.76 | 2.6 | 2.64 |
| seissol_tensor_contraction | blockgemm | blockgemm | **3.469** | **3.469** | 12.058 | 3.123 | 5.354 | **8.478** | 0.70 | 2.4 | 2.44 |
| seissol_tensor_contraction | fused | fused | **3.469** | **3.469** | 4.015 | 2.245 | 1.337 | **3.582** | 0.89 | 1.0 | 1.03 |
| cloudsc_monolith | chunked | chunked | **12.817** | **12.817** | 30.037 | 16.410 | 17.352 | **33.762** | 1.12 | 2.6 | 2.63 |
| cloudsc_monolith | persistent | persistent | **12.817** | **12.817** | 12.886 | 16.725 | 17.328 | **34.053** | 2.64 | 2.7 | 2.66 |
| cloudsc_monolith | safediv | safediv | **12.817** | **12.817** | 12.886 | 16.777 | 17.336 | **34.113** | 2.65 | 2.7 | 2.66 |
| cloudsc_monolith | skip | skip | **12.817** | **12.817** | 12.886 | 16.723 | 17.335 | **34.058** | 2.64 | 2.7 | 2.66 |
| cloudsc_monolith | sharedlog | sharedlog | **12.817** | **12.817** | 12.886 | 16.700 | 17.338 | **34.038** | 2.64 | 2.7 | 2.66 |
<!-- END TABLE -->

The same numbers, with the launch-count check per version, are in `case_study_data/figures/traffic_bounds.csv`.
