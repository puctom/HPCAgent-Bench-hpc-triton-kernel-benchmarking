# Case-study data: six Triton kernels at XL

Everything the report's plots need for the six case studies, measured one way: timings, accuracy, Nsight Compute
counters and the useful work of each kernel, in one SQLite file (`case_study.db`) with a CSV copy of every table
(`csv/`). Nothing in the database is typed in by hand: `tools/build_db.py` rebuilds it from `manifest.toml` and the
raw job outputs in `raw/`.

| Kernel | Owner | Precision | Versions |
|---|---|---|---|
| `lavamd` | Yagiz | fp64 | 7 (+ Rodinia and HeCBench CUDA as extras) |
| `qe_vloc_psi_k_acc` | Tomasz | fp32 | 9 |
| `minife` | Jan | fp64 | 10 |
| `sptrsv_level` | Jan | fp64 | 8 |
| `seissol_tensor_contraction` | Eliisabet | fp32 | 9 |
| `cloudsc_monolith` | Klejdi | fp64 | 5 |

The versions are the meaningful steps only: every idea that paid off, and every promising idea that did not
(`outcome = slower`). Small tuning steps are folded into the step they belong to; `idea` says what each one contains.
`origin = ours` marks the versions written in the cross-kernel round (2026-12-13).

## How it was measured

- **Official harness only.** Each version file (`versions/<kernel>/<label>.py`, a complete `<kernel>_triton.py`) is
  copied over the benchmark's Triton file and timed with `hpcagent-bench run-framework -f triton -p XL`, validated
  against the compiled reference (first call and a later call). Branch `case-study-data` = upstream main
  (`bf3895a2f`) + Klejdi's harness memory fix (without it CloudSC does not fit at XL) + this folder.
- **XL only, lowest precision that passes:** fp32 for vloc and SeisSol (the only two whose manifests allow it), fp64
  for the rest.
- **Repeats:** 10 timed calls per job after the harness's warm-up call, and 3 independent jobs (different days if
  possible), all on `studgpu-node01` (RTX 5060 Ti), each starting with an empty Triton cache. `version_summary`
  shows the spread between the three jobs; a version above 1% gets more calls and a note.
- **Accuracy:** during the timing jobs' own validations, a hook (`tools/hook/sitecustomize.py`) records for every
  output the largest error and `band_use` = max |a - r| / (atol + rtol |r|). Below 1 passes. It runs only inside
  validation, never inside a timed call.
- **Profiles:** one Nsight Compute capture per version of exactly one timed harness call (`run-framework -r 1`, the
  hook brackets the timed call with cudaProfilerStart/Stop). The metric list is fixed for all kernels
  (`tools/metrics.tsv`): DRAM and L2 bytes, executed fp64/fp32/fp16/integer instructions, pipe utilisation,
  occupancy, registers, spills. **Times under the profiler are not timings**; take times from `sample`.
- **Useful work** (`work`, for rooflines): flops and compulsory bytes from each algorithm, the same for every version
  of a kernel (`tools/work_counts.py` says how each is counted). Nsight counts *executed* flops, which include
  redundant and padded work; compare the two before plotting (see `team_plots/README.md`, "Roofline").
- **Baselines:** the primary baseline is the repo's Numba CPU code on 48 cores (Eliisabet's Euler runs, EPYC 9654),
  `primary_baseline = 1`. Extras: Rodinia/HeCBench CUDA for lavaMD (run through the harness, `kind = external`), and
  Jan's cuSPARSE references for miniFE and SpTRSV (his scripts, timed like the harness but outside it).

## Tables (see `schema.sql` for every column)

| Table | One row per |
|---|---|
| `kernel`, `version` | kernel; version (title, idea, outcome, parent, where the file came from, sha256) |
| `job`, `environment` | Slurm job (timing/profile/baseline, repeat 1-3); node, GPU, driver, CUDA, torch, Triton, commit |
| `run`, `sample` | version x timing job (validated?, first-call time incl. compile); every timed call in ms |
| `accuracy` | run x validation stage x output |
| `profile`, `profile_metric`, `metric_def` | version x profile job; metric per GPU kernel, and the whole call as `gpu_kernel = '*'` |
| `work` | kernel x quantity (`useful_flops`, `compulsory_bytes`, `io_bytes`, ...) |
| `baseline`, `baseline_sample` | baseline; every timed call per repeat |
| views `run_summary`, `version_summary` | median/min/max per run; per version across the three jobs |

```python
import sqlite3, pandas as pd
db = sqlite3.connect("case_study_data/case_study.db")
times = pd.read_sql("""SELECT v.kernel, v.label, v.ord, j.repeat_idx, s.ms
                       FROM sample s JOIN run r USING (run_id) JOIN version v USING (version_id)
                       JOIN job j USING (job_id) WHERE r.validated = 1""", db)
roof = pd.read_sql("""SELECT v.kernel, v.label, m.metric, m.value FROM profile_metric m
                      JOIN profile p USING (profile_id) JOIN version v USING (version_id)
                      WHERE m.gpu_kernel = '*'""", db)
```

The `canon.db` of each timing job (`raw/timing/<job>/canon.db`, runs `triton-<label>`) also works directly with
`team_plots/speedup.py --canon-db` and `roofline.py --canon-db`.

## Caveats

- CloudSC has no closed-form flop count: its `useful_flops` is the executed fp64 count of Klejdi's final version.
- miniFE's flop and byte counts use Jan's iteration count at XL (2 solves, 101 iterations).
- `band_use` uses the harness's own band, including its wider atol for long sums (`atol_eff`); `band_use_base` is
  the same without that allowance (SeisSol, for one, passes only because of it: base band use ~1.1-1.2).
- The harness's `compile_s` does not include Triton's JIT compile, which happens in the first call: use
  `first_call_s` (cold cache in every job) for compile cost.
- ECMWF's CUDA CloudSC is not included (it runs on different input data).
- The Numba baseline ran on another machine (Euler, EPYC 9654, 48 cores) and an older harness (v1.0.5; none of the
  six benchmark definitions changed since). It comes from Eliisabet's handoff `canon.db` (`raw/baseline/numba/`, her
  notes in its README.md): two separate runs of 20 calls; her default baseline is repeat 1 (`cpu-numba`). The two
  runs can differ a lot (lavaMD 2700 vs 1817 ms, vloc 4149 vs 3728 ms): say which one a plot uses. CloudSC has no
  Numba baseline yet.

## Running it (cluster)

Worktree `/scratch/users/ygueldal/case_study/repo` (branch `case-study-data`), venv
`/scratch/users/ygueldal/venvs/case-study-x86_64`. One job at a time:

```bash
python case_study_data/tools/check.py                                  # manifest vs files, before anything
sbatch --export=ALL,REPEAT=1 case_study_data/jobs/timing.sbatch        # then REPEAT=2, REPEAT=3
sbatch case_study_data/jobs/profile.sbatch                             # Nsight Compute + work counts
sbatch case_study_data/jobs/baseline.sbatch                            # cuSPARSE references
# smoke test (small inputs, all versions, 2 calls): PRESET=S REPS=2 REPEAT=0 ... timing.sbatch
```

Then copy `raw/` back and run `python case_study_data/tools/build_db.py`. Raw Nsight reports (`*.ncu-repz`) are
stored with git LFS.
