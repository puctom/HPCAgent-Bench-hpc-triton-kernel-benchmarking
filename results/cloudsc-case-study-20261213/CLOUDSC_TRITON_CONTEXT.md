# CloudSC in Triton: full context for another agent

Everything learned while porting, profiling and optimising the `cloudsc_monolith` benchmark (ECMWF's CloudSC cloud
microphysics) in Triton, December 2026. Written as standalone context: the reader has not seen the conversation.
The companion folder is `results/cloudsc-case-study-20261213/` on branch `klejdi/cloudsc-case-study` of the team
fork `puctom/HPCAgent-Bench-hpc-triton-kernel-benchmarking` (its `README.md` is the short version of this file).

Conventions: "XL" = the benchmark's preset XL; times are per call of the kernel; "cell" = one column at one level;
"program" = a Triton program instance (= a CUDA thread block). All numbers are FP64 on one RTX 5060 Ti unless stated.

---

## 1. The short version

- CloudSC is **FP64-compute-bound** on this consumer GPU (FP64 runs at 1/64 of FP32). Memory hardly matters.
- Three changes took XL from **638.9 → 427.7 ms (−33%)**, all bit-identical to the original's numerics except where
  stated: one persistent launch (−17.5%), safe FP64 division (−6.1%), a warp-wide skip check in the sink limiter
  (−13.6%). All four versions measured in one job, interleaved, rounds within 0.2%.
- The main Triton-specific costs: **`tl.where` computes every branch** (CUDA can skip a branch when no thread needs it),
  **register "arrays" cannot be indexed at runtime** (so data-dependent indexing becomes enumeration of all cases),
  and **long compile times** (~3 min for a ~2,100-line kernel).
- Per cell, ECMWF's hand-written CUDA was 1.4× faster than the 1-launch Triton version, which matched Triton
  executing 1.44× more FP64 instructions. With all three changes, Triton is estimated at ~1.05× of ECMWF's plain
  CUDA (a profile to confirm this exists but is not analysed yet).
- The benchmark harness had a memory bug (2× the data on the GPU at once); fixed upstream in spcl/HPCAgent-Bench#305.

---

## 2. Setup

### Hardware (RTX 5060 Ti, Blackwell consumer, sm_120)

| Property | Value |
|---|---|
| SMs | 36, each with 4 partitions |
| Registers | 65,536 per SM (16,384 per partition); max 255 per thread |
| Resident limits | 48 warps, 24 blocks per SM |
| FP64 | 2 lanes per SM, so one FP64 warp instruction occupies the pipe for 16 cycles |
| FP64 peak, spec | 36 × 2 lanes × 2 FLOP (FMA) × 2.57 GHz = **370 GFLOP/s** |
| FP64 peak, measured | **333 GFLOP/s** (FMA chains, `tools/micro_roofline.py`) |
| FP32 peak, measured | 22,237 GFLOP/s (67× FP64) |
| DRAM | 448 GB/s spec (128-bit GDDR7, 28 Gbit/s); **383 GB/s** measured (device copy) |
| Memory | 16 GB (15.57 GiB usable to PyTorch) |
| Clock | Nsight Compute locks it at 2.57 GHz; normal runs boost ~10% higher |

Occupancy cliffs (registers per thread → warps per SM): ≤255 → 8, ≤168 → 12, ≤128 → 16, ≤96 → 20, ≤80 → 24 (then
capped by the 24-block limit with 1-warp programs). Registers are allocated in units of 256 per warp-thread row:
255 regs → 256 × 32 = 8,192 per warp → 65,536 / 8,192 = 8 warps per SM.

### Benchmark

- HPCAgent-Bench `cloudsc_monolith` (`hpcagent_bench/benchmarks/scientific_computing/structured_grids/cloudsc_monolith/`),
  level 3 (a full application). Implementations: numpy, numba (parallel), Triton, plus harness-generated C/Fortran.
- Data layout: every array is (block, level, column) with 64 columns per block (`KLON = 64`, NPROMA style).
- Presets: S = 4 blocks, M = 829, L = 2,902, XL = 4,975 blocks (318,400 columns). 90 levels (`klev`), 91 for
  interface fields; physics runs from level 15 down (`NCLDTOP = 15`, 1-based), so 76 computed levels.
- Inputs are synthetic (the benchmark's initializer), FP64 only (the manifest allows fp64 only).
- All arrays together at XL: ~12.0 GiB (40,464 bytes per column).
- The benchmark enables the aerosol ice options `LAERICEAUTO` and `LAERICESED`; ECMWF's own test case has them off.

### Tools and environment

- Student cluster, Slurm, `--gpus=5060ti:1` gives 3 CPU cores. Nsight Compute needs
  `export PATH=/usr/local/cuda/bin:$PATH` in the job script.
- Timing script: `tools/probe_monolith.py` (`--module FILE --preset XL --variants BLOCK:WARPS[:PER_SM[:MAXNREG]] --reps N`),
  median of N runs after a first call, reports registers and spills.
- Benchmark runner: `hpcagent-bench run-framework -b cloudsc_monolith -f triton -p XL -r 3 [-t 300] --no-ledger`.

---

## 3. How the kernel maps CloudSC onto the GPU

- **One column per thread, 32 columns per program** (`BLOCK = 32`, `num_warps = 1`), so one program = one warp. A
  64-column block is two *tiles*; XL has 9,950 tiles.
- **Levels run sequentially inside the program.** The kernel makes five passes over the levels:

| Pass | Levels | Writes scratch rows | Reads scratch rows |
|---|---|---|---|
| Zero-init | 91 | 32–36 | – |
| Prologue | 90 | 0–31 | – |
| Main loop | 76 (k = 14…89) | 27–36 | 0–20, 33–35 |
| Flux pass | 91 | – | 32–35 |
| Final pass | 90 | – | 3, 17–20, 22–25, 27–30 |

- **Scratch buffer `ws`**: FP64 in global memory, shape (37 rows, 91 levels, columns), indexed
  `ws + (row * levels + k) * cw + lc`. The column index is fastest, so all accesses are coalesced (32 consecutive
  doubles per warp). Rows: 0–2 `ztp1`, `za`, `zaorig`; 3–11 saturation/phase helpers; 12–16 `zqx`; 17–21 `zqx0`;
  22–26 `zlneg`; 27–31 `zqxn`; 32–36 precipitation flux. Values that only pass from level k to k+1 stay in
  registers; anything that must survive a whole pass goes through `ws`. One thread would need 37 × 91 = 3,367
  doubles (6,734 registers); one program's slice is 0.86 MB, far more than shared memory (~100 KB per SM).
  Rows 21, 26, 31 and 36 (the vapour entries) are written but never read (~8% of scratch traffic, 11% of its size).
- **Scratch traffic** at XL ≈ 6,105 accesses × 8 B per column ≈ 19.4 GB, which explains almost all of the profiled
  DRAM traffic above the 12.9 GB minimum (34.0 GB total, 2.64× the minimum). Irrelevant in FP64, dominant in FP32.
- **Generator**: `tools/gen_cloudsc_monolith_triton.py` translates the numba column port stage by stage, keeping its
  operation order (outputs agree with numba to rounding at FP64). Per-species loops are unrolled, every `if` on a
  column value becomes `tl.where` (or a store mask), every float literal is wrapped in `f64(...)`. Options:
  `--safe-div none|hot|all`, `--fp32`, `--constants DIR` (ECMWF's constants), `--output`.
- The design of the original Triton port follows Yakup's `cloudsc/cloudsc_triton.py` (a separate CloudSC benchmark in
  the repo) and ECMWF's "hoist" CUDA variant: one global scratch buffer with a slice per block.

---

## 4. Triton lessons (general, not CloudSC-specific)

1. **Size the grid to the machine when per-program resources scale with the grid.** "One program per tile" is the
   Triton/CUDA default (free load balancing, portable). It breaks when every program needs its own scratch slice:
   the buffer grows with the problem. A **persistent kernel** (grid = resident programs, each loops
   `for tile in range(pid, ntiles, tl.num_programs(0))` and keeps one slice) caps scratch at the number of slots.
   Per-program reuse of a slice is safe because a program finishes one tile before the next; a shared
   `pid % slots` mapping would race, since the hardware gives no ordering between programs. CUDA's per-thread local
   memory does this implicitly (it is sized for resident threads only); Triton has no such local arrays.
2. **`tl.where` is predication, not branching.** Both sides are always computed for all lanes. CUDA's `if` skips a
   block when no thread of the warp takes it. Triton *can* branch, but only on a value that is uniform for the whole
   program: with `num_warps = 1`, `if tl.max(cond.to(tl.int32), axis=0) > 0:` skips exactly when CUDA would.
   Variables assigned inside such an `if` must exist before it (same type) if used after; block-local temporaries
   are fine.
3. **Register tensors cannot be indexed by a runtime value.** A per-column index into a small array (e.g. a 5×5
   matrix with a per-column row order) has to be enumerated: compute every case, select with `tl.where`. Cost grows
   with the number of cases (25 blocks instead of 5 in the CloudSC sink limiter). Alternatives: per-column scratch
   plus a gather, or the uniform skip check above.
4. **FP64 division has a slow software path** (`__cuda_sm20_div_rn_f64_full`) for awkward operands: numerator
   high word below ~6.6e-37 (as float), zero or denormal quotient, inf/NaN. Zero numerators (e.g. 0/x where there is
   no rain) are common in physics codes and trigger it. Fix that stays bit-identical: divide 1/1 in those lanes and
   rebuild the IEEE result with integer ops (code in §6.2).
5. **Bare float literals in comparisons are rounded to FP32 on the GPU.** Wrap them (`f64(0.5)`), or FP64 results
   drift.
6. **Compile time grows with kernel size**: ~3 min for the ~2,100-line kernel (255 registers, PTX → SASS dominates).
   The harness CLI's first-call limit is 200 s by default (`-t`); the config gives level-3 kernels 600 s. Rewriting
   every division site took compile time to ~10 min. Measure cold compiles with a fresh `TRITON_CACHE_DIR`; different
   launch parameters (e.g. `maxnreg`) mean a separate cache entry and a recompile.
7. **The Triton interpreter (`TRITON_INTERPRET=1`) runs kernels on the CPU**, slowly but exactly enough to prove a
   transformation bit-identical at small sizes (S preset: ~2.5 min). Scalar kernel arguments behave differently
   there (Python floats, no `.to`); create constants inside the kernel with `tl.full`.
8. **Loop-variable names can clash** with names used elsewhere in the generated kernel (a loop-carried `t` failed to
   compile); use distinct names (`tile`).
9. **Runtime integers that change per call** (`klev`, `ntiles`, buffer widths) belong in
   `@triton.jit(do_not_specialize=[...])`, otherwise each new value recompiles.
10. **Counting events inside a kernel**: per-program rows of counters with plain load/store (each program owns its
    row) avoid atomics and contention; sum on the host.
11. **Register capping (`maxnreg`) does not automatically help.** Here it just traded occupancy for spills.

---

## 5. Performance analysis

### Roofline and bounds (XL)

- Arithmetic intensity ~3.7 FP64 FLOP per DRAM byte vs a ridge of 0.83: **compute-bound**.
- FLOPs: one profiled launch of 19,904 columns executed 92.1 M warp-level FMAs (2 FLOP per thread) and 59.3 M other
  FP64 warp instructions (1 FLOP): (2 × 92.1 M + 59.3 M) × 32 / 19,904 ≈ 391,500 FLOP per column, 124.7 GFLOP at XL.
- Naive FP64 bound: 124.7 GFLOP / 370 GFLOP/s = **337 ms**. Memory bound: 12.9 GB / 448 GB/s = 29 ms.
- Instruction-mix bound: 39% of FP64 instructions are not FMAs but occupy the pipe equally (16 cycles per warp
  instruction): 151.4 M × 16 × (318,400 / 19,904) / (36 × 2.57 GHz) ≈ **419 ms** for this code's mix.
- Achieved (profiled, clock locked): 188 GFLOP/s with 16 launches, 227 GFLOP/s with 1 launch, i.e. 51% → 61% of the
  spec peak, 56% → 68% of the measured peak. Final version: 1.27× the naive bound (was 1.90×).

### Profile of the 1-launch version (Nsight Compute, XL)

- **FP64 pipe 86% busy.** 8 warps per SM (255 registers, 38–48 spills).
- **54% of executed instructions are NOPs** (30% of static instructions: 12,360 of 41,341). The compiler encodes
  fixed waits in each instruction's control bits (max 15 cycles); an FP64 result takes longer on this GPU, so it pads
  with NOPs. They are a symptom of long dependency chains, not wasted FP64 capacity: other warps use the pipe
  meanwhile. Count ≠ time.
- Stall cycles between a warp's instructions: short scoreboard 11.40, wait (fixed latency) 8.33.
- Instruction mix: NOPs 54%, FP64 arithmetic 16%, integer/FP32/other 11%, register moves 10%, selects (`tl.where`) 5%,
  branches/calls 4%, loads/stores 0.9%.

### Where the time goes (stall sampling mapped to source sections, `analysis/sections_xl.csv`)

| Section | Share of warp time | Note |
|---|---|---|
| Sink limiter | 22% | 25 enumerated blocks, see §6.3 |
| Rain evaporation | 12% | 4 powers (`pw = exp(y·log x)`), 2 sqrt, divisions, computed in every column |
| FP64 division slow path | 10% | fixed by safe division |
| Deposition (WBF) | 9% | |
| Saturation change | 8% | |
| Freezing of rain | 5% | |
| Implicit 5×5 solve | 5% | |
| Prologue: saturation fields | 4% | |
| Snow evaporation | 4% | |
| Riming | 4% | |
| Snow autoconversion | 3% | |
| 17 other sections | 15% | |

Time share per section ≈ its share of FP64 instructions (e.g. limiter 22% time, 21% FP64), consistent with an
FP64-bound kernel.

### How often a whole warp could skip a condition (XL, `runs/results_dinner/skip_xl.csv`)

Instrumented kernel (`tools/make_skip_probe.py`, `tools/skip_count.py`), outputs verified identical; same shares at M
and XL (the synthetic inputs repeat their column patterns).

| Block | Steps where none of the 32 columns needs it |
|---|---|
| Sink limiter, 25 species blocks | 68% on average (the diagonal of the order matrix never, most off-diagonal blocks mostly) |
| Melting | 72% |
| Homogeneous freezing | 57% |
| Implicit solve conditions | 50% |
| Falling species evaporate | 47% |
| New cloud forms | 37% |
| Freezing of rain | 32% (up to 96%) |
| Condensation | 29% |
| Rain evaporation, snow evaporation, riming | 1.3% (needed everywhere except one of 76 levels) |
| Deposition, snow autoconversion | 0% |

---

## 6. The three optimisations

### 6.1 One persistent launch (−17.5%)

**Problem.** The original gives each of the 9,950 programs its own scratch slice. All slices would be 8.6 GB
(1.7 MB per block), which does not fit next to ~12 GiB of data, so scratch was capped at 512 MiB (311 blocks = 622
programs per launch) and XL ran as **16 launches**. The GPU holds 288 programs (36 × 8); each launch is 2.16 rounds,
so its third round has only 46 programs and 242 idle slots, and the next launch cannot start (same scratch, launches
in order). That idle **tail** happens 16 times.

**Tail model.** Time = useful work + δ per launch. From 16 launches (602 ms) vs 4 launches (2 GiB scratch, 519 ms) in
one early job: δ ≈ 6.9 ms; in the final job (16 launches 638.9 ms vs 1 launch 527.1 ms): δ ≈ 7.5 ms. A tail costs
less than a full round (~14 ms) because the stragglers have an SM nearly to themselves. Launch overhead itself is
microseconds.

**Fix.** `nprog = min(ntiles, sms * WARPS_PER_SM)` = 288, scratch sized `nprog × 32` columns = 237 MiB at any size:

```python
G = KLON // BLOCK
pid = tl.program_id(0)
lc = pid * BLOCK + tl.arange(0, BLOCK)                 # my scratch columns, fixed for the whole run
for tile in range(pid, ntiles, tl.num_programs(0)):    # tiles pid, pid+288, pid+576, ...
    ib = tile // G                                     # block in the data
    jl = (tile % G) * BLOCK + tl.arange(0, BLOCK)      # its 32 columns
    ...
```

Each program gets 34 or 35 tiles (9,950 / 288 = 34.55), one tail at the end. Checks: 4 programs per SM → 583 ms
(slots idle); 16 per SM → same as 8 (only 8 fit). `WARPS_PER_SM = 8` is hard-coded from the 255-register count;
computing it from the compiled kernel would be more robust.

### 6.2 Safe division (−6.1%, bit-identical)

```python
def dv(a, b):                                          # inside the kernel, inlined
    ia = a.to(tl.int64, bitcast=True); ib = b.to(tl.int64, bitcast=True)
    ma = ia & 0x7FFFFFFFFFFFFFFF; mb = ib & 0x7FFFFFFFFFFFFFFF
    ok = (ma != 0) & (mb != 0) & (ma < 0x7FF0000000000000) & (mb < 0x7FF0000000000000)
    q = tl.where(ok, a, f64(1.0)) / tl.where(ok, b, f64(1.0))
    nan = (ma > EXP) | (mb > EXP) | ((ma == EXP) & (mb == EXP)) | ((ma == 0) & (mb == 0))
    inf = (ma == EXP) | (mb == 0)
    bits = tl.where(nan, 0x7FF8000000000000, tl.where(inf, 0x7FF0000000000000, 0)).to(tl.int64)
    bits = bits | tl.where(nan, 0, ((ia ^ ib) >> 63) << 63)
    return tl.where(ok, q, bits.to(tl.float64, bitcast=True))
```

The generator rewrites divisions with an AST pass (outermost first, matching normalised source segments). The 33
hottest sites (`HOT_DIVISION_LINES`) give −6.1%; all 138 sites give −8.5% but a ~10 min compile and last-bit
differences. Note: the comparison table's "division slow-path calls per warp-level" (~26.8 Triton vs ~26.2 / 25.2
CUDA) counts *all* CALL instructions, which for CUDA may include other routines; the slow path is probably triggered
mainly by genuinely zero/tiny values in both codes, not mainly by discarded `tl.where` lanes.

### 6.3 Warp-wide skip check in the sink limiter (−13.6%, bit-identical)

The limiter scales each species' sinks so it cannot lose more than it has, processing species in a per-column order
(sorted by how limited they are). The 5×5 transfer matrix lives in registers, so for each of the 5 order positions
the code computes the update for all 5 possible species and keeps the right one: 25 blocks of ~25 statements, each
starting `sel_N = iorder_k == j` and changing values only through `tl.where(sel_N ...)`. `tools/make_skip_kernel.py`
wraps each block:

```python
sel_86 = iorder_0 == 0
if tl.max(sel_86.to(tl.int32), axis=0) > 0:   # skip when no column needs it
    ...                                         # the block, unchanged
```

It checks that the blocks' temporaries (`zrowsum`, `zmm`, `neg_*`, `c_*`) are not read outside the blocks.
Verified bit-identical (CPU interpreter at S, GPU at M), registers/spills unchanged (255/48), XL 465.5 → 402.1 ms in
its own job and 495.2 → 427.7 ms in the final job. Cold compile ~182–195 s.

### What did not help

| Idea | Result |
|---|---|
| Register cap (`maxnreg` 168 / 128 → 12 / 16 warps per SM) | no gain (spills) |
| Column grouping (BLOCK/warps 64:2, 16:1) | no gain |
| 16 programs per SM | same as 8 |
| 4 programs per SM | slower (583 ms) |
| FP32 | 9.4× faster but wrong (§8) |

---

## 7. Final results

### All four versions, one job (`runs/results_final/stack4.csv`, XL, 3 interleaved rounds, within 0.2%)

| Version | ms | Step | Kernel |
|---|---|---|---|
| 16 launches (original) | 638.9 | | `cloudsc_monolith_triton_chunked.py` |
| 1 launch | 527.1 | −17.5% | `cloudsc_monolith_persistent_regcap.py` |
| + safe division | 495.2 | −6.1% | `cloudsc_monolith_triton_new.py` |
| + skip check | **427.7** | −13.6% | `cloudsc_monolith_skip.py` |

Earlier jobs measured the same versions at 602–628 / 496–516 / 466–485 / 402 ms: the same kernel varies by up to
~6% between jobs, so **only compare within one job**, and interleave versions over rounds.

### Benchmark runner with the final version (empty Triton cache, `-t 300`, harness fix applied)

| Preset | Validation | Later-call validation | Median |
|---|---|---|---|
| S | SUCCESS | SUCCESS | 7.1 ms (preset took 205 s incl. the cold compile) |
| M | SUCCESS | SUCCESS | 74.5 ms |
| XL | SUCCESS | SUCCESS | 428.3 ms |

With the default `-t 200`, the cold first call at S timed out (compile ≈ 190 s + overhead). The safe-division
version had passed at 200 s (S 7.9, M 84.5, XL 466.3 ms in an earlier job).

---

## 8. Comparisons

### ECMWF's CUDA (dwarf-p-cloudsc), same GPU

- Built from ECMWF's sources (`cudacmp/`, Apache-2.0) for sm_120:
  `nvcc -O3 -lineinfo -maxrregcount=128 --ptxas-options=-O3 -use_fast_math -arch=sm_120 -rdc=true -DHAVE_HDF5`, with a
  small HDF5 shim reading the input converted to raw files. Variants: plain (`cloudsc_c`, per-thread local arrays),
  hoist (global arrays for all blocks, like the original Triton design), k-caching (loops fused, only levels k and
  k−1 kept, no scratch).
- Data: ECMWF's input file, 100 real columns × 137 levels, repeated to 131,072 columns; 123 computed levels.
  Validated against ECMWF's reference output. Kernel time taken from the "@ core" line (the TOTAL line includes
  host↔device copies).
- Profiled under Nsight Compute at the locked clock:

| | ns per column-level | FP64 warp instructions per warp-level |
|---|---|---|
| Triton, 1 launch | 22.67 | 3,608 |
| ECMWF CUDA, plain | 17.47 | 2,648 |
| ECMWF CUDA, k-caching | 16.04 | 2,513 |

- Both keep the FP64 pipe ~85% busy, so time follows FP64 instruction count (1.41× time vs 1.44× instructions).
  Likely sources of Triton's extra instructions: no skipping of conditional blocks (`tl.where`) and the limiter's 25
  vs 5 blocks. Not measured per source.
- Optimised Triton estimate: 22.67 × (427.7 / 527.1) ≈ **18.4 ns**, i.e. ~1.05× plain and ~1.15× k-caching.
  **A profile of the optimised version is in `runs/results_profile/` (raw + SASS CSV) but not analysed yet**: add it
  to `RUNS` in `tools/compare_profiles.py`, then `charts/scripts/make_cuda_chart.py <ns>`. Never compare a
  normal-clock timing with these profiled numbers: the same kernel timed reads ~6% faster than profiled.
- **Caveat: different inputs** (synthetic vs real data, 76 vs 123 levels). The data decides how often whole warps can
  skip work, which is exactly the mechanism behind the gap. A same-input comparison is open (§11).
- ECMWF's CUDA computes the rain-evaporation powers separately (`MYPOW(zlambda, ...)`), so the shared-log trick (§11)
  would be an edge it does not have; safe division likewise.

### Other baselines

| Comparison | Result |
|---|---|
| Numba (benchmark's parallel version), same inputs, 3 cores | M 3.08 s, L 10.95 s, XL 18.27 s; ~43× slower than 427.7 ms (different jobs, a few % variance) |
| Harness-generated C / Fortran (serial), M | 17.9 s / 15.8 s, not representative of hand-written Fortran |
| Yakup's separate `cloudsc` benchmark, Triton | validates S–XL; XL 102.6 ms on 79,862 columns × 68 levels (~24 ns per computed column-level vs ~20 here; different benchmark) |
| Literature: GT4Py CloudSC (Ubbiali et al., GMD 18, 529, 2025) | 65,536 columns × 137 levels; DaCe GPU backend up to 2× slower than hand-optimised CUDA/HIP, similar to OpenACC, faster than Loki. Only ratios carry over (other GPUs). |

### FP32 (precision limits: hardware vs Triton)

- Same kernel generated with `--fp32`: 512.0 vs 54.7 ms at XL (**9.4×**, one job), best with 32 programs per SM;
  then memory-bound (DRAM ~67% busy, mostly scratch traffic).
- But wrong: tendencies off by up to ~57%, cloud cover by ~90%; plain numpy in FP32 gives the same errors, so it is
  the algorithm's sensitivity, not Triton. The benchmark allows FP64 only.
- So: the FP64 cost is the hardware (1/64 rate); Triton's own cost is extra instructions from predication, not
  precision.

---

## 9. Benchmark harness issues

| Issue | Cause | Fix |
|---|---|---|
| XL OOM on a 16 GB GPU, any implementation | `Test.run` kept the validation outputs (`frmwrk_out`, 5.4 GiB) through `timed_run`; `CallPlan.before_each` placed new copies before releasing the previous `_mutable`, `_call`, `result` (17.4 GiB at the first timed copy, >2× the data later) | 6 lines releasing both first: `patches/harness_release.patch`, upstream **spcl/HPCAgent-Bench#305** |
| Numba reference crashes at every size | the job's 3 CPUs span NUMA domains of unequal size | `export HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1` |
| C reference killed at XL | host RAM (40 GB job limit) | `--mem=64G` |
| Cold first call > 200 s | CLI default `-t 200` | `-t 300` (config budget for level 3 is 600 s) |

---

## 10. Method notes and corrected mistakes

- Compare versions **within one job, interleaved over rounds**; the same kernel varies up to ~6% between jobs/nodes.
- Profiled numbers (locked 2.57 GHz) and normal timings (boost) must not be mixed.
- Stale files on the cluster caused several failed jobs; every job script now checks that each file is the version it
  expects (grep for a marker, `cmp` against the repo copy) before running.
- Corrections made along the way (do not repeat them):
  - "Fixed-latency stalls = ordinary arithmetic" was wrong; those stalls sit on the NOP padding.
  - "CUDA hits the division slow path half as often (13.45 vs 26.8)" was wrong: 13.45 was a different metric
    (FP64 adds per cycle); the CALL counts are ~26 in both.
  - The first harness OOM explanation blamed only `before_each`; the actual first failure was the kept validation
    outputs (confirmed by replaying the copy order: the failed allocation was a 222 MiB `klev+1` array).
  - A roofline point at 251 GFLOP/s mixed clocks; the clock-consistent profiled value is 227.

---

## 11. Open items (by expected value)

1. **Analyse `runs/results_profile/`**: measured per-cell time and FP64 instruction count of the optimised version vs
   CUDA (replaces the 18.4 ns estimate).
2. **Same-input comparison with ECMWF's CUDA**: run Triton on ECMWF's data (`tools/run_ecmwf.py`,
   `kernels/cloudsc_monolith_ecmwf*.py` use ECMWF's constants). Blocked: with `LAERICEAUTO`/`LAERICESED` on and
   ECMWF's zero aerosol fields (`pnice = 0`) the kernel divides by zero (NaN). Needs a variant with both off.
3. **Shared-log trick in rain evaporation (12%)**: λ = a^F, so λ^c = exp(c·F·log a) and 1/λ^c = exp(−c·F·log a):
   1 log + 2 exp instead of 4 log + 4 exp, no divisions by powers, x^1.5 = x·√x. Same pattern in freezing of rain
   (`pw(zlambda, RCL_CONST6R)`). Not bit-identical (needs the tolerance check). Also shrinks code, which helps the
   compile time.
4. **More skip checks**: melting (72%), homogeneous freezing (57%), implicit solve (50%), freezing of rain (32%).
   Their structure differs from the limiter's (computations precede the condition), so each needs care.
5. Drop the dead scratch rows 21, 26, 31, 36.
6. Compute `WARPS_PER_SM` from the compiled kernel's register count.
7. A PR with the kernel once the cold compile has margin under 200 s, or with an agreed `-t`.

---

## 12. Where everything is (branch `klejdi/cloudsc-case-study`)

`results/cloudsc-case-study-20261213/`:

| Path | Content |
|---|---|
| `README.md` | short version of this file |
| `kernels/` | `_chunked` (original), `persistent`, `_regcap` (1 launch), `_divhot` = `triton_new` (safe division), `_divall`, `_fp32`, `_skip` (final), `_skipcount` + `.json` (instrumented), `_ecmwf*` |
| `tools/` | generator, `make_skip_kernel.py`, `make_skip_probe.py`, `probe_monolith.py`, `check_identical.py`, `skip_count.py`, `micro_roofline.py`, `precision_check.py`, `compare_exact.py`, `time_numba.py`, `sections.py`, `sass_map.py`, `compare_profiles.py`, `run_ecmwf.py`, `parse_cuda.py` |
| `jobs/`, `jobs/logs/` | every Slurm script as run, with logs |
| `runs/` | raw outputs: `results/` (early jobs: timings, profiles' CSV exports), `results_dinner/` (ceilings, skip counts, Numba/C/Fortran, Yakup's cloudsc, FP32), `results_final/` (four-version stack, harness), `results_skip/`, `results_harness/`, `results_profile/` |
| `analysis/` | `sections_xl.csv`, the Triton-vs-CUDA profile table |
| `cudacmp/` | ECMWF CUDA comparison (sources, shim, build/run/parse scripts, data) |
| `charts/`, `charts/scripts/` | the presentation charts and the code that draws them |
| `patches/harness_release.patch` | the harness fix (PR #305) |
| `EXCLUDED.txt` | Nsight reports, archives, binaries left on the cluster (`~/play`) |

The same branch's second commit puts `kernels/cloudsc_monolith_skip.py` in place as the benchmark's Triton
implementation.
