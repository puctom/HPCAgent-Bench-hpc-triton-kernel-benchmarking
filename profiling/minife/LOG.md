# minife: optimization log

Kernel: `hpcagent_bench/benchmarks/scientific_computing/sparse_linear_algebra/minife/`.
XL: (192+1)^3 = 7,189,057 rows, 27-point stencil, ~194M nonzeros, fp64 only, 2 implicit steps of
CG (max 100 iterations each, tol 1e-10). Baseline: Numba, one AMD EPYC 9654 socket, **4701.8 ms**
(team handoff canon.db, run `cpu-numba`; repeat run 4741.8 ms).

| Version | XL ms | vs v0 | vs Numba | Date | Log |
|---|---:|---:|---:|---|---|
| v0 | 15054.3 | 1.00x | 0.31x | 2026-12-02 | `logs/v0_XL_2026-12-02_2015.log` |
| v1a | 2523.6 | 5.97x | 1.86x | 2026-12-02 | `logs/v1a_XL_2026-12-02_2026.log` |
| v1b | 2237.3 | 6.73x | 2.10x | 2026-12-02 | `logs/v1b_XL_2026-12-02_2028.log` |
| v2a | 1198.0 | 12.57x | 3.92x | 2026-12-02 | `logs/v2a_XL_2026-12-02_2030.log` |
| v2b | 1123.0 | 13.41x | 4.19x | 2026-12-02 | `logs/v2b_XL_2026-12-02_2031.log` |
| v3 | 1121.4 | 13.42x | 4.19x | 2026-12-02 | `logs/v3_XL_2026-12-02_2032.log` |
| v4 | 1039.5 | 14.48x | 4.52x | 2026-12-02 | `logs/v4_XL_2026-12-02_2033.log` |
| v5 | 1015.5 | 14.82x | 4.63x | 2026-12-02 | `logs/v5_XL_2026-12-02_2119.log` |
| v6 | 1199.3 | 12.55x | 3.92x | 2026-12-02 | `logs/v6_XL_2026-12-02_2121.log` |
| v7 | 792.5 | 19.00x | 5.93x | 2026-12-02 | `logs/v7_XL_2026-12-02_2152.log` |
| v8 | 765.1 | 19.68x | 6.15x | 2026-12-02 | `logs/v8_XL_2026-12-02_2231.log` |
| v7b_csr_stream_spmv (old/, was v7b) | 1486.2 | 10.13x | 3.16x | 2026-12-02 | `logs/v7b_csr_stream_spmv_XL_2026-12-02_2205.log` |
| v0_naive (old/) | 15512.7 | 0.97x | 0.30x | 2026-12-02 | `logs/v0_naive_XL_2026-12-02.log` |
| v0_old (old/) | 15680.7 | 0.96x | 0.30x | 2026-12-02 | `logs/v0_old_XL_2026-12-02_1859.log` |
| v1_upstream_spmv_dot (old/) | 1568.9 | 9.60x | 3.00x | 2026-12-02 | `logs/v1_upstream_spmv_dot_XL_2026-12-02_1616.log` |
| v2_csr_adaptive_spmv (old/) | 1248.0 | 12.06x | 3.77x | 2026-12-02 | `logs/v2_csr_adaptive_spmv_XL_2026-12-02_1653.log` |

---

## v0_naive (2026-11-13, measured 2026-12-02)

- **What:** 1:1 port of the NumPy reference. Scalar-loop CSR matvec (one program per row, sequential
  `for k` over the row), single-program dot products read back to the host with `.item()` (2 host syncs
  per iteration), one launch per `waxpby`/`daxpby` plus two `fill_` launches for its scalars.
- **Result:** 15512.7 ms per call at XL (RTX 5060 Ti, studgpu-node09, validated, median of 20) = 0.30x Numba.
  ~155 ms per CG iteration, while streaming the matrix once should take a few ms.
- **Profile** (`profiles/v0_naive_XL.md`, `.ncu.txt`; RTX 5060 Ti, 2026-12-02): GPU busy 99.8% of the call.
  SpMV 88.8% of GPU time at 24 GB/s (5% of 448 GB/s); dots 10.4% at 15 GB/s; vector updates 0.8%;
  host syncs ~30 ms (negligible at XL; 17% of the call at M).
  ncu: `matvec_kernel` DRAM throughput 5%, **SM throughput 94%**, occupancy 99% -> instruction bound: Triton runs
  the per-row scalar loop redundantly on all 128 threads of the program. `dot_kernel`: grid of 1 block,
  occupancy 8%. `vector_update_kernel`: DRAM 86-91% (already at the bandwidth roof).
- **Bottleneck:** the SpMV (89%), then the single-program dots (10%).
- **Triton notes:** scalar code in a Triton program is not "one thread": every thread of the block executes it.

## v1_upstream_spmv_dot (2026-12-02)

- **Change:** SpMV -> `spmv_v1` (copy of `spmv/spmv_triton.py`: one program per row, the row as one masked
  64-lane vector + `tl.sum`, autotuned); dots -> `dot_v1` (copy of `cg/cg_triton.py`'s `cupy.dot`). Nothing else.
- **Result:** 1568.9 ms (validated) = **9.9x v0, 3.0x faster than Numba**.
- **Profile** (`profiles/v1_upstream_spmv_dot_XL.md`, `.ncu.txt`): SpMV still **85.8%** of GPU time, now 248 GB/s
  (55% of peak); vector updates 8.3%; dots 5.9% at 252 GB/s -- fp64 `cupy.dot` is an elementwise multiply + CUB
  reduction (+ copy), 3 kernels, not a single cuBLAS call. ncu `spmv_v1_kernel`: autotune picked 1 warp
  (32 threads) per row-program, DRAM 54.5%, occupancy 46%, SM 74%; 27 of 64 lanes busy per row.
- **Bottleneck:** still the SpMV, at about half the bandwidth roof -> headroom in the SpMV kernel itself.

## v2_csr_adaptive_spmv (2026-12-02)

- **Change:** SpMV -> `CSRAdaptiveSpMV` (spmv_v2, user-supplied CSR-Adaptive design; adapted to fp64 accumulation
  and int64 indices). For minife: one tile kernel of 32 rows x 32 lanes per program (27/32 lanes busy) + a W=8
  kernel for the 8 corner rows. Row plan built once per call on the host. Dots/updates unchanged.
- **Result:** 1248.0 ms (validated) = **12.4x v0, 1.26x v1, 3.77x faster than Numba**.
- **Profile** (`profiles/v2_csr_adaptive_spmv_XL.md`, `.ncu.txt`): GPU busy 86.7% (v1: 97.8%).
  SpMV **75.4%** of GPU time (824 ms, 8.0 ms per SpMV vs 13.1 ms in v1) at **406 GB/s = 91% of peak** (min-bytes
  model); ncu main tile kernel: DRAM 84%, occupancy 99%. Vector updates 12.4%, dots 8.3%.
  New cost: the plan -- `row_offsets` device->host copy 41.5 ms + host bucketing; host/idle time 168 ms per call
  (v1: 35 ms), ~13% of the call.
- **Bottleneck now:** the SpMV is still the largest part but is at ~90% of the bandwidth roof for the bytes it
  moves, so a faster kernel alone cannot gain much; gains must come from (1) fewer bytes per SpMV: int64 -> int32
  column indices (16 -> 12 B per nonzero, -25% SpMV traffic); (2) the ~130 ms host plan overhead; (3) fusing the
  vector updates and dots (20% together) into fewer passes over the vectors.
- **Triton notes:** W and R must be compile-time constants (one specialization per bucket); the row bucketing has
  to happen outside the kernel.

## Restart from a readable baseline (2026-12-02)

v0_naive, v1_upstream_spmv_dot and v2_csr_adaptive_spmv moved to `minife/old/` (still selectable by name at the time; today none of the `old/` variants is in
`VERSIONS`, and of their code only `old/minife_triton_v7b_csr_stream_spmv.py` is kept in the repo). The
optimization restarts from `v0`, the same naive algorithm written readably. The first readable baseline (now
`old/v0_old`) used the Triton tutorial's 1024-element programs on 128 threads (8 elements per thread) in the
elementwise kernels and the dot; `v0` and every version up to v2b use ONE element per thread there, and several
elements per thread come in only as optimizations (v2b for the dot, v3 for the vector updates). Measurements of
v1a-v2b taken before that change are kept in `results/superseded_2026-12-02/` (canon.db runs `superseded-*`).

## v0_old (2026-12-02; archived in old/, replaced by v0)

- **What:** old/v0_naive rewritten readably: no generic waxpby/daxpby + MODE switch; one small kernel per CG vector
  step (`residual`, `update_p`, `update_x`, `update_r`), alpha/beta computed inside them from the dot results on the
  GPU (no `fill_` launches). Same naive SpMV (one 128-thread program per row, scalar loop over the nonzeros) and
  one-program dot; same control flow, 2 `.item()` syncs per iteration.
- **Result:** 15680.7 ms (validated, median of 20, studgpu-node09) = 0.30x Numba; v0_naive measured 15512.7 ms on
  node01, so the same within node-to-node noise.
- **Profile** (`profiles/v0_old_XL.md`, `.ncu.txt`): GPU busy 99.8% of the call.
  SpMV **88.0%** (13,811 ms, 134 ms per SpMV, 24 GB/s = 5% of peak); dot **11.2%** (1,759 ms, 8.7 ms per dot,
  13 GB/s); vector updates 0.8% (each ~0.38 ms, ncu DRAM 90%: at the bandwidth roof). Host (cProfile): 99.6% of
  the wall waiting in `.item()`, Triton launches 41 ms, torch ops 17 ms, Python 8 ms; GPU idle 32 ms.
  ncu: `spmv_kernel` DRAM 5%, **SM 94%**, occupancy 99% -> instruction bound (scalar loop run by all 128 threads);
  `dot_kernel` grid of 1 block, occupancy 8%, DRAM 2%.
- **Bottleneck:** the SpMV (88%), then the one-program dot (11%). Host overhead is negligible at XL.

## v0 (2026-12-02)

- **What:** the naive baseline: old/v0_naive written readably, one small kernel per CG vector step (`residual`,
  `update_p`, `update_x`, `update_r`; alpha/beta computed inside them from the dot results on the GPU). ONE element
  per thread in every parallel kernel (128-element programs on 128 threads); the dot is one program of 128 threads;
  the SpMV is one 128-thread program per row with a scalar loop over the row. 2 `.item()` syncs per iteration.
- **Result:** 15054.3 ms (validated) = 0.31x Numba.
- **Profile** (`profiles/v0_XL.md`, `.ncu.txt`): SpMV **91.4%** (13,719 ms, 133 ms per SpMV, 24 GB/s; ncu DRAM 5%,
  **SM 94%**: instruction bound, the scalar loop runs on all 128 threads); dot 7.8% (1,164 ms, 5.8 ms per dot; one
  program, occupancy 8%); vector updates 0.8% (~0.40 ms each, ncu DRAM 87%, SM 87%).
- **Bottleneck:** the SpMV.

## v1a (2026-12-02)

- **Change:** SpMV only. One program per row with `num_warps=1` (32 threads); nonzero i of the row in lane i (27 of
  32 threads busy on an interior row), `tl.sum` at the end. Requires <= 32 nonzeros per row (minife: 27 max).
- **Result:** 2523.6 ms (validated) = **5.97x v0, 1.86x faster than Numba**.
- **Profile** (`profiles/v1a_XL.md`, `.ncu.txt`): SpMV 133 -> 12.4 ms per call, 266 GB/s (59% of peak), 49% of GPU
  time. ncu: block of 32 threads, **theoretical occupancy 50%** (24 blocks per SM x 1 warp of the 48-warp limit),
  achieved 45.9%, DRAM 59%. The one-program dot is now 46% (1,161 ms).
- **Bottleneck:** SpMV (occupancy-limited) and the one-program dot, about equal.
- **Triton notes:** no thread id; work reaches threads only through vector operations, and the vector width must
  match `num_warps` x 32 or the vector is replicated across warps.

## v1b (2026-12-02)

- **Change:** SpMV launch shape only: 4 rows per program (4 x 32 tile, `num_warps=4`, 128 threads), one sum per row.
- **Why:** v1a's occupancy (24 blocks x 1 warp = 50%).
- **Result:** 2237.3 ms (validated) = **1.13x v1a, 6.73x v0, 2.10x faster than Numba**.
- **Profile** (`profiles/v1b_XL.md`, `.ncu.txt`): ncu `spmv_kernel`: theoretical occupancy **50% -> 100%**, achieved
  45.9% -> 94.0%, DRAM **59% -> 78.6%**; SpMV 12.4 -> 9.1 ms per call (358 GB/s, 80% of peak). 4 rows per program
  measure the same as a 2-row variant (DRAM 79%): the aimed-for 90% is not reached, so the block shape is not what
  holds the SpMV at 80%. Dot 52% of GPU time (1,158 ms).
- **Bottleneck:** the one-program dot.
- **Triton notes:** warps per block only via `num_warps`, work per block only via the tile shape; both powers of 2.

## v2a (2026-12-02)

- **Change:** dot only. n/1024 programs of 1024 threads (`num_warps=32`), one element per thread; partial sums +
  `sum_kernel` (one program) over the 7,021 partials.
- **Result:** 1198.0 ms (validated) = **1.87x v1b, 3.92x faster than Numba**.
- **Profile** (`profiles/v2a_XL.md`, `.ncu.txt`): dot 1,158 -> 121 ms per call. ncu `dot_partial_kernel`: r.r 620 us
  at DRAM 22%, p.Ap 629 us at DRAM 42%, SM 69%; **theoretical occupancy 66.7%** (an SM holds 1536 threads: one
  1024-thread block). Now SpMV 79%, vector updates 11%, dot 10%.
- **Bottleneck of the dot:** one load per thread in flight, a 1024-thread reduction per 1024 elements, 2/3 occupancy.

## v2b (2026-12-02)

- **Change vs v2a:** dot programs of 128 threads: 8 elements per thread as 4 pairs of consecutive fp64 (16-byte
  loads), full blocks unmasked. PTX checked: `ptx/loads.md`.
- **Result:** 1123.0 ms (validated) = **1.07x v2a, 13.4x v0, 4.19x faster than Numba**.
- **Profile** (`profiles/v2b_XL.md`, `.ncu.txt`): dot 121 -> 42.5 ms per call; ncu r.r 141 us, p.Ap 279 us, both
  **DRAM 95%**. (The `.md`'s "122% of peak" for the dot is the min-bytes model counting 2 arrays per dot; r.r reads
  one; corrected ~91%.) Now SpMV 85%, vector updates 11.3% (each ~0.40 ms, ncu DRAM 87%, SM 87%), dot 3.9%.
- **Bottleneck:** SpMV; the vector updates spend as much in the per-element fp64 division as in memory.

## v3 (2026-12-02)

- **Change:** elementwise kernels only (`residual`, `update_p`, `update_x`, `update_r`): v2b's technique, 1024-element
  programs on 128 threads, 8 elements per thread, 16-byte loads/stores on full blocks.
- **Result:** 1121.4 ms (validated) = 1.00x v2b (within noise), 13.4x v0, 4.19x Numba.
- **Profile** (`profiles/v3_XL.md`, `.ncu.txt`): ncu update kernels DRAM **87% -> 91%**, SM **87% -> 20%** (the
  fp64 division alpha = rr / pAp is now done once per 8 elements), 402 -> 385 us per launch; vector updates
  124.9 -> 122.4 ms per call. Small: at one element per thread they were already at 87% DRAM.
- **Bottleneck:** SpMV (85%, DRAM 79%).

## v4 (2026-12-02)

- **Change:** SpMV reads int32 column indices (`cols` cast once per call): 12 instead of 16 bytes per nonzero.
- **Result:** 1039.5 ms (validated) = **1.08x v3, 14.5x v0, 4.52x faster than Numba**.
- **Profile** (`profiles/v4_XL.md`, `.ncu.txt`): SpMV 9.10 -> 8.33 ms per call (-8%) although its bytes drop by
  ~24%; the cast costs 5.8 ms once per call. ncu `spmv_kernel`: DRAM **78.5% -> 62.9%**, SM throughput **79.5% ->
  83.4%**. The SpMV was co-limited by memory and instructions (~80% each since v1b -- why 4 rows per program did not
  help); with fewer bytes the instructions limit it: index arithmetic, masks, 3 loads + 1 FMA per nonzero, a 5-step
  32-lane `tl.sum` per row, 5 of 32 lanes idle.
- **Now:** SpMV 83% of GPU time (instruction-limited), vector updates 12.5%, dot 4%. Next levers: fewer instructions
  per nonzero in the SpMV, and fusion (v5, written) to cut array passes.

## v5 (2026-12-02)

- **Change:** SpMV launch shape only: 32 rows per program on 4 warps (Triton repeats the 4 x 32 layout, so each
  thread handles 8 rows, one nonzero of each; same work per row, 8 rows' loads in flight per thread).
- **Why:** v4's SpMV at DRAM 63%, SM 83%, neither saturated -> try more memory-level parallelism.
- **Result:** 1015.5 ms (validated) = 1.02x v4, 14.8x v0, **4.63x faster than Numba**.
- **Profile** (`profiles/v5_XL.md`, `.ncu.txt`; sweep `profiles/spmv_rows_sweep_XL.md`): SpMV 8.33 -> 8.03 ms per
  call; ncu DRAM 63.6%, SM 84.5%, occupancy 99%. Sweep (SpMV alone, 4 warps): 4 / 8 / 16 / 32 rows = 8.28 / 8.06 /
  8.04 / 8.07 ms, bit-identical results. More loads in flight barely help: the SpMV is instruction-limited.

## v6 (2026-12-02)

- **Change:** fusion: p.Ap inside the SpMV (`spmv_dot_kernel`, per-program partials + two small reduction kernels);
  `update_x` + `update_r` + r.r in one kernel (`update_xr_kernel`). 12 -> 9-10 array passes and 8 -> 6 launches per
  iteration.
- **Result:** 1199.3 ms (validated) = **0.85x v5: slower.**
- **Profile** (`profiles/v6_XL.md`, `.ncu.txt`): dots 42.6 -> 1.5 ms per call; `update_xr` 0.82 ms per iteration =
  `update_x` + `update_r` (0.81 ms): free. But `spmv_dot_kernel` 10.1 ms per call vs 8.0 ms (ncu 11.1 vs 8.8 ms):
  registers per thread **40 -> 48**, register block limit 12 -> 10, theoretical occupancy **100% -> 83%**, plus more
  instructions in an instruction-limited kernel (SM 85%), DRAM 64% -> 50%.
- **Lesson / Triton notes:** register allocation is the compiler's; a small fusion can cost a whole occupancy step,
  and there is no knob to cap registers per thread from Triton (no `__launch_bounds__` / `maxrregcount`). A v6b with
  only the `update_xr` half (SpMV unfused) would keep the free part.

## One-program dot: 1 vs 8 elements per thread (side finding, 2026-12-02)

v0_old's one-program dot (1024 elements per step on 128 threads) took 7.96 ms for r.r; v0's (128 per step) 6.03 ms.
With 1024 per step Triton picks `sizePerThread = [2]` but the mask (n not a multiple of 16) forces scalar loads, so
each warp-wide load reads every other fp64 over 512 B: half of every request is used and the next instruction
fetches the other half. ncu L1 hit rate 75% -> 50% (r.r reads one array twice), as predicted. A single SM is
limited by the requests it can keep in flight, so half-used requests cost it directly; a full-GPU kernel would
not notice (the DRAM is the limit and the second half is an L1 hit).

## Timing check: harness vs longer warm-up (2026-12-02)

`profiling/tools/profile_kernel.py --warmup 5 --calls 30` on v5 and v6 (`timing_check/`, plot
`plots/timing_check_XL.png`, job `jobs/2026-12-02_minife_v5_v6_timing.sh`), against the harness's 1 warm-up + 20:

| Version | Harness median (mean +- std, n=20) | Check median (mean +- std, n=30) | Diff | Warm-up calls (ms) |
|---|---:|---:|---:|---|
| v5 | 1015.4 (1015.9 +- 1.9) | 1009.9 (1009.1 +- 1.7) | -0.5% | 3970, 1008, 1006, 1006, 1006 |
| v6 | 1199.1 (1199.4 +- 0.8) | 1191.3 (1191.2 +- 0.1) | -0.7% | 4480, 1186, 1186, 1186, 1191 |

Only the first call is slow (Triton JIT / cache load, ~3-3.5 s extra); from the second call on the times are steady,
so the harness's one warm-up is enough. Run-to-run spread is 0.01-0.2%. The check reads 0.5-0.7% lower than the
harness for both versions (a systematic offset of the timing method, e.g. the harness's own per-call overhead), so
ratios between versions agree (v6/v5: 1.181 harness, 1.180 check). The harness numbers stay the final numbers.

## Library reference: the same CG with cuSPARSE + cuBLAS (2026-12-02)

`profiling/tools/reference_cusparse_minife.py` (job `jobs/2026-12-02_minife_ref_cusparse.sh`, output
`profiles/ref_cusparse_XL.md`/`.json`): the reference's CG control flow (2 host syncs per iteration) with
`cupyx.cusparse.spmv` (cuSPARSE generic SpMV, CSR, default algorithm, int32 indices + int32 row offsets) and
`cupy.cublas.dot` / `axpy` / `scal`. Not graded; the "vendor library" point of comparison. Result vs Triton v4 on the
same input: max relative difference 1.6e-15.

| Full call (XL) | ms | Timed |
|---|---:|---|
| library CG (cuSPARSE + cuBLAS) | **830.0** (5 calls, +-0.1) | CUDA events, after 1 warm-up |
| Triton v5 | 1009.9 (timing check) / 1015.5 (harness) | CUDA events / harness |

| Part (GPU time per call) | library CG | Triton v5 |
|---|---:|---:|
| SpMV (103x) | **617 ms** (6.0 ms each, 91% of 448 GB/s) | 827 ms (8.0 ms each, 69%) |
| vector updates | 166 ms (cuBLAS needs scal + axpy for p = r + beta p) | 128 ms |
| dots | 40 ms | 43 ms |

The whole gap is the SpMV. old/v2_csr_adaptive (int64 indices, "91% of peak") and v5 (int32, "69%") both take 8.0 ms
per SpMV: the percentage only differs because the old kernel moves more bytes in the same time. Since v4 the SpMV
is instruction-limited, so its bandwidth % stopped being the right measure; time per SpMV is. cuSPARSE does the same
work in 6.1 ms, i.e. with fewer instructions per nonzero (closed source; the usual technique is fewer lanes per row
with several nonzeros per lane -> v7).

## v7 (2026-12-02)

- **Change:** SpMV lane mapping only (base v5): a 32 rows x 8 lanes tile, an unrolled 4-step loop, lane l sums the
  row's nonzeros l, l+8, l+16, l+24 in a register, then a 3-step reduction across 8 lanes. Compiles to
  `threadsPerWarp = [4, 8]`: each warp handles 4 rows at once. (A 32 x 8 x 4 tile without the loop compiles to v5's
  code: Triton spreads it as 32 threads per row.) PTX per row: 13.8 -> 5.8 instructions, shuffles 1.25 -> 0.19.
- **Why:** v5's SpMV instruction-limited (SM 84.5%, DRAM 64%); cuSPARSE does the same SpMV in 6.1 ms vs 8.0 ms.
- **Result:** 792.5 ms (validated) = **1.28x v5, 19.0x v0, 5.93x faster than Numba**. Timing check
  785.5 ms (+-0.15) vs the cuSPARSE + cuBLAS CG 830.0 ms: **1.06x faster than the library CG** (same timing method).
- **Profile** (`profiles/v7_XL.*`): SpMV 5.87 ms per call (ncu 5.82 ms), DRAM **96.6%** (426 GB/s), SM 37.4%,
  48 registers, occupancy 83% (no longer matters: memory-limited). SpMV 604.6 of 775 ms GPU time (78%), updates
  128 ms, dots 43 ms: all three now at the bandwidth limit.
- **Triton notes:** no direct "k threads per row" control; several elements per thread must be written as an
  explicit loop over a smaller tile so the compiler picks the intended layout. nsys hung on the first profiling run
  (re-run in job 7487 succeeded).

## v7b, now old/v7b_csr_stream_spmv (2026-12-02)

- **Archived:** moved to `minife/old/minife_triton_v7b_csr_stream_spmv.py` (much slower than v7); records renamed.

- **Change:** alternative SpMV (base v5): 37 rows per program, their nonzeros back to back in one flat 1024-slot
  vector (CSR-stream style, padding 16% -> 2.4%), `tl.cumsum` + two `tl.gather` per row.
- **Result:** 1486.2 ms (validated) = **0.53x v7**. SpMV 12.6 ms per call; ncu 13.9 ms, SM 84%, DRAM 41%,
  8 KB shared memory, 5 barriers. The scan + gathers cost far more than the padding saved: idle lanes cost
  instruction slots, not bandwidth, and were never the main overhead.
- **Triton notes:** power-of-2 tiles force the scan approach for unpadded rows; Triton's scan/gather go through
  shared memory with barriers, much heavier than a warp-segmented reduction in CUDA.

## Timing check v7 / v7b (job 7487, `timing_check/`)

| Version | Harness median (n=20) | Check median (mean +- std, n=30) | Diff | Warm-up calls (ms) |
|---|---:|---:|---:|---|
| v7 | 792.5 | 785.5 (785.5 +- 0.15) | -0.9% | 2743, 791, 786, 786, 786 |
| v7b_csr_stream_spmv | 1486.2 | 1481.7 (1481.0 +- 1.4) | -0.3% | 3165, 1479, 1479, 1479, 1479 |

Bandwidth columns of all profile summaries recomputed with `profiling/tools/resummarize.py` (int32 indices from v4,
1.5 arrays per dot on average); kernel times unchanged.

## v8 (2026-12-02)

- **Change:** v6's fusion on top of v7: `spmv_dot_kernel` (v7's 8-lane SpMV + p[row] load + per-program p.Ap
  partial, then `sum_partial_kernel` + `sum_kernel`) and `update_xr_kernel` (x, r updates + r.r partials).
  Launches per iteration 8 -> 6. Static PTX of the SpMV: 5.8 -> 7.1 instructions per row, 1 -> 3 barriers.
- **Why:** v7: all kernels near the bandwidth limit, so only fewer bytes can help; v7's SpMV has spare instruction
  issue (SM 37%), which v5's (v6's base) did not.
- **Result:** 765.1 ms (validated) = **1.04x v7, 19.7x v0, 6.15x faster than Numba** -> GRADED. Timing check
  754.2 ms (+-0.26; warm-ups 2375, 755, 754, 754, 754) = **1.10x faster than the cuSPARSE + cuBLAS CG** (830.0 ms).
- **Profile** (`profiles/v8_XL.*`): GPU busy 775.3 -> 740.8 ms. `spmv_dot_kernel` 5.87 ms per call = v7's SpMV
  (ncu 5.83 ms, DRAM 96.5%, SM 37 -> 53%, 48 registers, occupancy 83%): fused for free. Dots 42.5 -> 1.5 ms.
  `update_xr` 0.82 ms per iteration = `update_x` + `update_r` (same 6 array accesses; fusing x and r saves only
  a launch). `update_p` 0.38 -> 0.44 ms per call (in v7 the r.r dot just before it left r partly in L2).
- **Lesson:** the same fusion lost 15% on v5 and gains 4% on v7: whether fusing into a kernel pays depends on what
  limits that kernel. Fuse into memory-limited kernels with spare issue, not into instruction-limited ones.


## Official miniFE CUDA as reference (2026-12-02)

Mantevo miniFE `cuda/` (ELL, fp64), ported to sm_120, built without MPI, run at 193^3 (= our XL): **8.00 ms per CG
iteration** (wall, 3 runs within 0.05%), GPU 7.39 ms (SpMV 5.79, waxpby 1.19, dots 0.41). Triton v8: ~7.27 ms wall,
7.13 ms GPU -> **v8 ~1.10x faster per iteration**. Its ELL SpMV is 1.4% faster than our CSR one (no row_offsets);
v8 wins on the fused dots and lower host overhead. Details, patches and caveats: `reference_official_cuda/SUMMARY.md`.

## HeCBench miniFE-cuda as reference (2026-12-02)

HeCBench `src/miniFE-cuda` (CSR, one thread per row; built unmodified for sm_120) at 193^3: **16.25 ms per CG
iteration** (wall, median of 3), GPU 13.28 ms (SpMV 11.66 ms, uncoalesced). Triton v8 ~7.27 ms -> **2.2x faster**;
the official miniFE CUDA (8.00 ms) is the stronger reference. Details: `reference_hecbench_cuda/SUMMARY.md`.

## Benchmark protocol (job 7507, 2026-12-02, `rigorous/`)

Each version in its own process: 5 warm-up calls (timed, discarded) + 30 CUDA-event-timed calls, fresh inputs per
call (untimed); v7, v8 and the cuSPARSE reference in 3 processes; official miniFE 10 runs, HeCBench 5 runs; nvidia-smi
state before/after (P8 30 C -> P0 33 C; clocks not lockable). Medians with distribution-free 95% CIs, speedups with
bootstrap CIs: `profiling/tools/stats_minife.py` -> `summary/stats.json`, `stats.md`.
v8 753.92 ms [753.90, 753.94]; 19.90x v0, 6.24x Numba, 1.100x cuSPARSE+cuBLAS (829.6 ms), 1.068x official miniFE
CUDA per iteration (7.46 vs 7.97 ms), 2.18x HeCBench (16.25 ms). Max RSD 0.15%, processes agree within 0.04%.

## Roofline (job 7518, 2026-12-03, `roofline/`)

ncu counters of every kernel of one full XL call per version (fp64 DADD + DMUL + 2 DFMA thread instructions,
DRAM read + write bytes, L2 bytes); theoretical point = algorithmic flops (46.8 GFLOP per call) and compulsory DRAM
traffic (perfect cache: 404.3 GB for v0-v3, 327.5 GB for v4/v5/v7 incl. the int32 cast, 310.2 GB for v6/v8);
performance = flops / median call time of this protocol. `profiling/tools/roofline_minife.py` ->
`roofline/roofline_XL.{pdf,png,md,json}`.

- Measured DRAM traffic = 0.98-0.99x compulsory for EVERY version (L2 keeps a little between kernels): the speedups
  came from streaming the same bytes faster (6% of 448 GB/s in v0 -> 91% in v8), plus fewer compulsory bytes from
  int32 indices (v4) and fusion (v6/v8). No version wasted DRAM traffic.
- Executed fp64 flops >> useful: v0 109x (scalar code runs redundantly on all 128 threads of a program: v0 executes
  5.1 TFLOP at 340 GFLOP/s = 92% of the fp64 peak, i.e. compute-bound on redundant work); v1a-v6 ~4x (padded lanes
  multiply too; the 5-step row reduction runs on all 32 lanes); v7 1.66x (8 lanes: a quarter of the reduction work);
  v2b -> v3 206.7 -> 178.3 GFLOP = the per-element divisions removed from the updates.

## v9, v10 from the case study; v11 (2026-12-14)

v9 (fp32 matrix values + reliable updates) and v10 (upper half of the symmetric matrix, fp64 atomics) were written in
the case-study cross-kernel round and committed by Yagiz to `case-study-data` (`3639c1506`); copied here unchanged as
`minife_triton_v9.py` / `_v10.py` (commit `b49d1f681`). Case-study XL medians (3 jobs x 10 calls, not bench.sh):
v8 765.2, v9 686.4, v10 651.4 ms. v9 lowers the matrix values to fp32 (passes the fp64 validation through reliable
updates); v10 is fp64 throughout.

**Bottleneck of v10** (case-study ncu, job 15222): `sym_spmv_kernel` 453 of ~650 ms, DRAM 72% busy, **fp64 pipe 83%**,
i.e. limited by fp64 throughput, not memory (v8's SpMV: DRAM 97%, fp64 53%). Executed per stored slot (115 M slots =
n rows x 16, 13.9 real entries per row): 2 DMUL + 1 DFMA + 3 DADD. SASS (sm_120, compiled on the login node with
Triton's nvdisasm) shows why: the 16-lane `tl.sum` is a 4-step butterfly run on every lane, and the compiler computes
each product twice (DMUL to shuffle, DFMA with the partner); plus 1 DMUL for the mirrored entry.

**v11** = v10 with (a) v7's trick in the half-storage SpMV: 4 lanes x 4 entries per row, each lane sums its entries
with DFMA in a register, then a 2-step butterfly; (b) p.Ap from the same kernel: p^T A p = 2 p^T U p - p^T D p, summed
per row there (the diagonal is the first upper entry, checked by its column), so `dot_partial_kernel` (28 ms,
11.6 GB per call) is gone. Static SASS, fp64 instructions per slot (incl. the per-thread p.Ap tail):
v10 6.0; v11 4.5 (32 rows/program, 48 regs), **3.9 (64 rows, 72 regs, chosen)**, 3.1 (128 rows, 128 regs). Expected:
fp64 time ~290 ms < DRAM time ~335 ms, so the SpMV should be memory-bound again; call ~651 -> ~500 ms (estimate, not
measured).

**Result (job 15450, 2026-12-14, studgpu-node09, bench.sh, validated, canon.db `triton-v9/v10/v11`):** XL medians
v9 681.2, v10 647.5, **v11 551.4 ms** (1.17x v10, 1.39x v8 764, 8.53x Numba); S 40.8 ms. All validations SUCCESS.
Estimate was ~500 ms: v11's SpMV is not yet at the memory floor; profile it (ncu: DRAM %, fp64 pipe %) before the
next step. GRADED -> v11.

## v12 (2026-12-14): deferred x update

v11 profile (job 15455, torch + ncu): sym_spmv_dot 354 ms, DRAM 93.8% (414 GB/s), fp64 pipe 70% -> memory-bound;
update_xr 83 ms (~94%), update_p 60 ms (87%). Everything streams near the roof, so only fewer bytes help.
Not done: 16-bit col - row offsets and int32 upper-half row offsets, as they would cap sizes a GPU can still hold.
v12 moves x += alpha p into the next p update (reads p anyway): 9 vector passes per iteration instead of 10,
~5.7 GB less per call. **Job 15460** (same job, validated incl. XL later-call): **v12 537.3 ms**, v11 551.6 ms ->
1.027x, -14.2 ms (estimate 14 ms). S 41.5 ms. GRADED -> v12. Whole call ~208 GB / 537 ms = ~387 GB/s (86% of peak).
