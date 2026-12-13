# CloudSC case study (Triton, `cloudsc_monolith`)

Klejdi Sevdari, DPHPC HS 2026, mentor Yakup Budanaz. Everything measured on the student cluster's RTX 5060 Ti (16 GB,
36 SMs, FP64 at 1/64 of the FP32 rate), FP64, preset XL unless stated: 4,975 blocks × 64 = 318,400 columns,
90 levels of which 76 are computed (from level 15 down).

## Result

Three changes to the Triton implementation, measured in one job (`runs/results_final/stack4.csv`, the four versions
interleaved over 3 rounds, rounds within 0.2%):

| Version | XL | Step | Kernel file |
|---|---|---|---|
| 16 launches (original, as on `main`) | 638.9 ms | | `kernels/cloudsc_monolith_triton_chunked.py` |
| 1 launch (persistent kernel) | 527.1 ms | −17.5% | `kernels/cloudsc_monolith_persistent_regcap.py` |
| + safe division (33 hot sites) | 495.2 ms | −6.1% | `kernels/cloudsc_monolith_triton_new.py` |
| + skip check (sink limiter) | **427.7 ms** | −13.6% | `kernels/cloudsc_monolith_skip.py` |

Total −33%. This branch also puts the last version in place as the benchmark's implementation
(`hpcagent_bench/.../cloudsc_monolith/cloudsc_monolith_triton.py`). It passes the benchmark's runner at S, M and XL
(validation and later-call validation), but its cold first call takes ~205 s at S, so run it with `-t 300`: the CLI
default is 200 s (the config's budget for level-3 kernels is 600 s). Every change is bit-identical to the version
before it except where noted.

## The three changes

1. **One persistent launch** (−17.5%). The original gives every program its own slice of a scratch buffer (37 fields
   × 91 levels per column), which is 8.6 GB at XL next to ~12 GiB of data, so it was capped at 512 MiB and ran as 16
   launches, each ending in an idle tail. Now the grid is the number of resident programs (36 SMs × 8 = 288), each
   loops over tiles (`for tile in range(pid, ntiles, num_programs)`) and reuses one slice: 237 MiB at any size, one
   launch, one tail. Tail model: δ ≈ 7.5 ms per launch end. `WARPS_PER_SM = 8` is hard-coded from 255 registers per
   thread.
2. **Safe division** (−6.1%, bit-identical). ~10% of warp time was the FP64 division slow path
   (`__cuda_sm20_div_rn_f64_full`), taken for zero/tiny/inf operands. `dv(a, b)` divides 1/1 in those lanes and
   rebuilds the exact IEEE result from the bits. Applied to the 33 hottest sites; all 138 sites gives −8.5% but a
   ~10 min compile and last-bit differences.
3. **Warp-wide skip check on the sink limiter** (−13.6%, bit-identical). The limiter processes species in a per-column
   order; the 5×5 matrix lives in registers, so the code computes all 25 (step, species) blocks and selects with
   `tl.where`. Each block is now wrapped in `if tl.max(sel.to(tl.int32), axis=0) > 0:` (one program = one warp, so this
   skips exactly when CUDA would). Measured: whole warps can skip 68% of the 25 blocks.

## Profiling findings (Nsight Compute, clock locked at 2.57 GHz)

- FP64-bound: arithmetic intensity ~3.7 FLOP/B vs ridge 0.83. FP64 pipe 86% busy. 51% → 61% of the spec FP64 peak
  (370 GFLOP/s) from 16 launches to 1 launch; 56% → 68% of the measured peak (333 GFLOP/s, `tools/micro_roofline.py`).
- 54% of executed instructions are NOPs padding dependent FP64 instructions (a warp's FP64 instruction occupies the
  SM's 2 FP64 lanes for 16 cycles); only 8 warps fit per SM (255 registers).
- Time by section (1-launch version, XL): sink limiter 22%, rain evaporation 12%, division slow path 10%,
  deposition 9%, saturation change 8%, ... (`analysis/sections_xl.csv`).
- Skip potential per condition (`runs/results_dinner/skip_xl.csv`, instrumented kernel, outputs identical): limiter
  blocks 68%, melting 72%, implicit solve 50%, freezing of rain 32%, but rain evaporation, snow evaporation and riming
  only 1.3% (needed in every warp at all but one level), so skipping cannot help those.

## Comparisons

- **ECMWF's CUDA** (dwarf-p-cloudsc, built and run on the same GPU, `cudacmp/`): per column and level, profiled:
  Triton 1 launch 22.67 ns, CUDA plain 17.47 ns, CUDA k-caching 16.04 ns. Triton executed 1.44× more FP64
  instructions per cell (3,608 vs 2,648 / 2,513), matching the time gap; likely cause: `tl.where` computes every
  branch, CUDA skips when no thread needs it, plus the limiter's 25 vs 5 blocks. Optimised Triton estimated at
  ~18.4 ns (profiled 22.67 × the measured speedups). **A profile of the optimised version is in
  `runs/results_profile/` but not analysed yet** (add it to `RUNS` in `tools/compare_profiles.py`). Caveats: different
  inputs (synthetic, 76 levels vs ECMWF's real data, 123 levels, 131,072 columns); the "division slow-path calls"
  row of the comparison counts all CALL instructions, which for CUDA may include other routines.
- **Numba** (the benchmark's parallel version, same inputs, 3 cores of a GPU job): 18.27 s at XL, ~43× slower than
  427.7 ms (`runs/results_dinner/monolith_numba_*.txt`). The harness's generated C/Fortran are serial and slower
  (~16–18 s at M).
- **FP32** (same kernel, `--fp32`): 9.4× faster (512.0 vs 54.7 ms, one job), then memory-bound; but tendencies are off
  by up to ~57% and cloud cover by ~90%, and plain numpy in FP32 shows the same, so it is the algorithm, not Triton.
  The benchmark allows FP64 only.
- **Yakup's `cloudsc` Triton** (separate benchmark): validates S–XL, XL 102.6 ms on 79,862 columns × 68 levels.

## Harness fix (upstream)

`CallPlan.before_each` placed fresh input copies while the previous call's arrays were alive, and `Test.run` kept the
validation outputs through the timed runs, so XL ran out of memory on a 16 GB GPU for any implementation.
`patches/harness_release.patch` (6 lines) fixes it; opened upstream as spcl/HPCAgent-Bench#305. The job scripts apply
it temporarily and revert it.

## Layout

| Folder | Content |
|---|---|
| `kernels/` | Every kernel version timed: `_chunked` (original), `persistent` / `_regcap` (1 launch), `_divhot` = `triton_new` (safe division), `_divall`, `_fp32`, `_skip` (final), `_skipcount` (+ `.json`, instrumented), `_ecmwf*` (ECMWF constants) |
| `tools/` | `gen_cloudsc_monolith_triton.py` (generator: `--safe-div none/hot/all`, `--fp32`, `--constants`), `make_skip_kernel.py`, `make_skip_probe.py`, `probe_monolith.py` (timing, `--module FILE --variants BLOCK:WARPS[:PER_SM[:MAXNREG]]`), `check_identical.py`, `skip_count.py`, `micro_roofline.py`, `precision_check.py`, `compare_exact.py`, `time_numba.py`, `sections.py` / `sass_map.py` (profile → sections), `compare_profiles.py` (Triton vs CUDA table), `run_ecmwf.py` (ECMWF data; blocked, see below) |
| `jobs/` | The Slurm scripts as run; `jobs/logs/` their logs |
| `runs/` | Raw results per folder as written by the jobs (CSV, text, Nsight CSV exports) |
| `analysis/` | Tables derived from the profiles |
| `cudacmp/` | ECMWF CUDA comparison: sources (Apache-2.0), build/run/parse scripts, test data |
| `charts/` | Slide charts; `charts/scripts/` draws them (numbers in the scripts point to their source file) |
| `patches/` | The harness fix |

Nsight reports (`*.ncu-rep*`), archives (`*.tgz`) and binaries are not committed (see `EXCLUDED.txt`); the CSV exports
are. Always compare timings within one job: the same kernel varies by up to ~6% between jobs.

## Reproduce (on a GPU node, from this folder, with the benchmark installed)

```bash
python tools/probe_monolith.py --preset XL --variants 32:1 --reps 5 --module kernels/cloudsc_monolith_skip.py
python tools/check_identical.py kernels/cloudsc_monolith_triton_new.py kernels/cloudsc_monolith_skip.py --preset M
hpcagent-bench run-framework -b cloudsc_monolith -f triton -p XL -r 3 -t 300     # needs the harness fix at XL
python tools/gen_cloudsc_monolith_triton.py --safe-div hot --output new.py           # regenerate; then:
python tools/make_skip_kernel.py new.py skip.py
```

## Open items

1. Analyse `runs/results_profile/` (measured per-cell time of the optimised version vs CUDA).
2. Same-input comparison with ECMWF's CUDA: run Triton on ECMWF's data (`tools/run_ecmwf.py`). Blocked so far by a
   configuration mismatch: the benchmark enables `LAERICEAUTO` / `LAERICESED`, ECMWF's test case has them off with zero
   aerosol fields, so the kernel divides by zero (NaN). Needs a variant with both switched off.
3. Rain evaporation (12%): its four powers of λ can share one logarithm (1 log + 2 exp instead of 4 + 4); same in
   freezing of rain. Not bit-identical; also cuts code, which helps the ~205 s cold compile.
4. Scratch rows 21, 26, 31, 36 (vapour entries) are written but never read.
5. Compute `WARPS_PER_SM` from the compiled kernel's register count instead of hard-coding 8.
6. A PR with the kernel once the compile time has some margin.
