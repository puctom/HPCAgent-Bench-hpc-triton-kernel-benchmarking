# Historical SeisSol launch notes

See the [handover README](README.md) for the installed implementation, later runs, and archive locations. The notes below record the November release integration and launch procedure. Their local backup directory and old Triton test path refer to the November checkout. The [cumulative run probe](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/probe.py) records the later NumPy validation procedure.

Updated 2026-11-30. Read this before running the historical `run.sh`; that runner still uses three CPU threads, mostly FP64, old result conventions, and IQR whiskers. Preserve it and its results as exploratory evidence.

## Current release handoff: v1.0.5

- The 2026-11-30 request authorizes integrating upstream **v1.0.5**, commit `b0ef01841b31d7fb4d3b9425f523b24d7b3015e2`. Upstream `main` already contains later commits; this integration uses the exact release tag.
- Branch: `ekaasik/seissol-tensor-optimization`; integration parents are `f774ea14715ce863adcc86961eaeafb569519c55` (the completed v1.0.0 merge) and v1.0.5 above. The user authorized dependency setup, CPU checks, commits and pushes on 2026-11-30, including an independent update of `main` from `3aa6a6c601ecfa5348ba1d66c500a916b716efc5`. Main retains its own port versions. Check `git status`, `git log`, and `git merge-base --is-ancestor v1.0.5 HEAD` for completion; while `MERGE_HEAD` exists, HEAD alone does not identify the prepared tree and another pull/rebase must wait.
- SHA-256 checks preserve all **51 original team ports**, all **15 pre-existing dirty/untracked files**, and all **six ledger implementation/sync files** byte for byte. No team kernel directory changed upstream between v1.0.0 and v1.0.5. The only conflict joined `importlib.util` for the team ledger with upstream's new `json` import in `support/collect/sweep.py`; both imports and both recording paths remain. The index retains exactly the original 62-file team delta relative to upstream, with this handoff updated separately.
- The v1.0.5 benchmark loader resolves **50 ports** on each branch, including the earlier directory renames. The preserved `lu_solver_triton.py` has **no manifest or reference**: upstream removed that benchmark in `68763595e`, before v1.0.0. This condition predates the personal-branch update; main's upgrade from v0.5.0 adopts that upstream retirement. Both integrations retain its port source without claiming it is runnable.
- Backup and evidence: ignored local directory [`results/upgrade-v1.0.5-20261130T125718Z/`](../../results/upgrade-v1.0.5-20261130T125718Z/). `before.json` records original paths, hashes, branch/HEAD, and local files; `files/` preserves their bytes; `ports-after.json` records loader discovery and post-merge hashes. Test, CLI, merge, and ledger-check logs are kept there. Copy this directory separately when archiving; ignored files do not travel with a commit or push.
- Initial dependency-independent checks: **59 passed** using `pytest --noconftest`, without the global test fixtures. All **984 staged Python files** in the personal-branch release delta parsed. Its staged/worktree whitespace checks passed; main inherits two unchanged upstream whitespace findings in `docs/serving/README.md` and a transcript fixture. Temporary-database checks passed for paired synthetic samples, source storage, idempotent retries, the real `LedgerTarget` source-capture path, and upstream canon `reps_ms`/`tune_time`. These were not benchmark measurements or old-schema migration checks.
- After authorization, `uv sync --frozen --extra nvgpu` synchronized the existing environment: `hpcagent-bench`, `hpcagent-agent`, and `dace-extended` are **1.0.5**, `dace-relayout` is **0.1.2**, and `pyelftools` is **0.33**. The previous `elftools` import blocker is resolved. All four CLI help checks (`run-framework`, `job baseline`, `plot kernel-speedups`, and `compare`) load on both source trees. Original files from the twelve removed/replaced distributions are backed up in `/tmp/hpcagent-v1.0.5-environment-before.tar`; package inventories and the frozen-sync log are in the evidence directory. `/tmp` is temporary storage.
- The normal CPU integration selection on **each branch** recorded **149 passed, five failed** with global fixtures enabled and `HPCAGENT_BENCH_GRADING_SEAL=false`: three direct ledger calls omit `sources`, one old-schema ledger migration lacks `user`, and one optimizer check cannot link OpenBLAS. All five match failures recorded before merging (**55 passed, six failed** in the earlier, smaller selection; upstream removed one of its two failing optimizer tests). No new failure appeared in this selection; the full repository suite was not run. Ledger/sync implementation files were not modified to repair the existing failures.
- No GPU execution, cluster allocation, or benchmark measurement was performed. Scheduled GPU correctness and compiled-reference validation remain before benchmarking. Use the completed team revision and v1.0.5 lockfile on both clusters; a source merge and CPU integration checks do not establish GPU correctness.

## Paste into a future Codex session

> Read `AGENTS.md`, `.agents/README.md`, `.agents/instructions.md`, `.agents/context/README.md`, and `experiments/seissol_tensor_contraction/LAUNCH.md`. Inspect Git status and any pending release merge first; preserve all local work. The latest authorized source target is v1.0.5; older local context and the historical v1.0.0 handoff below describe the earlier integration. My focus is an in-depth SeisSol tensor-contraction case study: explain the math and current implementation, investigate CUDA/tensor-core instruction use and GEMM mappings, build a manual roofline model, and propose evidence-led optimizations. Inspect the actual references, manifest, tests, existing profiles, and v1.0.5 harness before proposing changes. Explain target files, hypotheses, ablations, and correctness checks before implementation; do not launch jobs, install dependencies, commit, or push without authorization. Final CPU baselines belong on Euler with eight physical cores; final GPU timings use resident data, matched precision/size, 20 timed calls, stated warmups, raw samples, variance, and bootstrap CIs. Start by reporting the current state and the next concrete experiment, not by rewriting the kernel.

## Historical v1.0.0 integration

- Branch: `ekaasik/seissol-tensor-optimization`; original HEAD `f423aff47ea9e4fd2d3e8c2be81bc2c08c927c33`.
- Official target: upstream **v1.0.0**, `1c3503029a32e04dea8310be4de6014d52e0fbc1`.
- This earlier release merge was subsequently committed as `f774ea14715ce863adcc86961eaeafb569519c55`. The later integration described above targets v1.0.5. Deploy the completed team revision to both clusters, including the intended experiment files; do not switch to a bare upstream tag.
- Conflicting Triton baselines retain team source contents. Directory moves include `kleinman_bylander_nonlocal` → `ls3df_kleinman_bylander_nonlocal`, `daubechies_dwt2d` → `dwt2d_daubechies`, and `cegterg`, `vexx`, `vloc_psi_k_acc` → `qe_cegterg`, `qe_vexx_k`, `qe_vloc_psi_k_acc`. These are compatibility moves, not new implementations or optimization work.
- The team ledger CLI/options and raw-sample recording remain. The sweep conflict combines the upstream resolved per-kernel dtype with the existing ledger hook; ledger/sync source files are unchanged.
- Upgrade backup: `/tmp/seissol-v1-upgrade-20261125T064824Z/` contains original dirty/untracked/context files, their hashes, pre-upgrade HEAD, and team source hashes; `/tmp/seissol-v1-upgrade-current` points there. `/tmp` is temporary, not an archival store. Existing raw result directories are untouched.
- No environment sync or GPU validation is implied by this source merge. The existing environment can load the merged CLI; use the checked-in v1.0.0 lockfile for future environment setup.

Historical checks on the v1.0.0 merged tree:

- CLI help for `run-framework`, `job baseline`, `plot kernel-speedups`, and `compare` loads; launch-template shell syntax and local documentation links check successfully.
- Baseline-sweep/SeisSol-initializer tests: **56 passed**. Sweep/canon/ledger selection: **10 passed, four failed**. Small SeisSol sparsity/reference checks: **two passed, three deselected**.
- Host-compatible CLI checks: **32 passed, two deselected**, using `HPCAGENT_BENCH_GRADING_SEAL=false` on this namespace-restricted host. The two excluded optimizer tests require OpenBLAS unavailable here. The initial full CLI run exposed the missing-ledger test stub (now adjusted by one line), host seal refusal, and missing OpenBLAS; it did not pass.
- All four ledger failures reproduce at the original HEAD (three missing-`sources` errors and one old-schema `user` migration error). Ledger/sync implementation files remain unchanged; report those to the owner before relying on old-schema migration. The real `LedgerTarget` path supplies sources, unlike those direct-call tests.
- Source hashes confirm all **51 team Triton ports** and seven other team implementation/tooling files retain their contents; moved directories are accounted for. The CLI and sweep retain the team hook while accepting upstream changes. The original untracked kernel/runner/test/plot code is preserved.
- No GPU execution, benchmark measurements, dependency installation, commits, or pushes were performed. Two whitespace findings in the staged release (a documentation EOF blank line and transcript trailing space) also occur in upstream v1.0.0 and were left untouched.


## First technical session

1. Read the SeisSol NumPy implementation, initializer, manifest, Numba override, naive/current Triton sources, and tests. Show the equation and stage dimensions. Keep official sparse-pattern inputs distinct from the optional dense experiment.
2. Inspect historical reports linked from [README.md](README.md), especially the profile's limitations. Verify current correctness in an authorized GPU allocation, then check the v1.0.5 compiled-reference harness at S before any performance run.
3. Capture generated IR/PTX/SASS and supported profiler counters for the actual GPU/dtype. Explain whether scalar FMA or tensor instructions execute and why; FMA gains alone do not prove tensor cores are absent. Investigate 84-by-9 shapes, padding, layout, sparse work, and precision constraints.
4. Derive stage FLOPs/bytes, intermediate/metadata traffic, and a manual roofline. Label theoretical roofs and any 85% bandwidth assumption. Identify the limiting stage before choosing an optimization.
5. Propose one controlled ablation at a time. Compare ordinary calls, metadata/allocation overhead, and separately labeled graph replay/persistent approaches. Apply equivalent algorithmic changes to CPU baselines where meaningful. Distinguish Triton/compiler limitations from hardware, workload, and implementation choices.

## Measurement contract

Use the existing CLI/framework timers, compiled-reference validator, teammate ledger, and `hpcagent_bench.stats` functions. No second harness. Sources: [sample](../../docs/sample_sc_triton.md), [measurement/statistics](../../docs/measurement_statistics.md), [Triton contract](../../docs/triton_authoring.md), and [CPU](../../examples/sc_triton/cpu_baseline.sbatch)/[GPU](../../examples/sc_triton/gpu_triton.sbatch) job examples.

- SeisSol v1.0.0/v1.0.5 presets: S=1024, M=16384, L=90762, XL=442500 elements, each with Q/I `(batch,84,9)`. Old M/L/XL labels refer to different batches. Keep actual shapes and source identity with results.
- Use S to check wiring, then XL for final presentation if memory/time permit; document any reduction. Budget for harness copies, validation, and the three-direction temporary, not only Q/I. Prefer `fp32-if-allowed`, record the resolved dtype, and retain FP64 correctness checks. Never silently use reduced precision to enable tensor cores.
- Retain **20 timed calls**, with explicit one-call warmup unless a documented experiment changes it. The `measurement.repeat` setting is 20, but `run-framework`'s argparse default is **10**. The stock CPU example passes no `-r`; changing `HPCAGENT_BENCH_MEASUREMENT_REPEAT` alone does not fix it. The commands below explicitly use `-r 20`.
- `run-framework` executes the installed sibling without containers. `agent --native` is the separate no-container agent/judge path; do not append `--native` to `run-framework`. The ledger's `native` timing series also means something different: framework/device timing.
- Triton inputs are copied to device before the harness's call timer. Transfers and validation are outside steady-state timing; allocations and metadata inside `kernel()` remain timed. The optional `prepare()`/graph replay path must be named separately; it changes preparation/amortization boundaries.
- Use a fresh experiment ID for independent runs. Skip-existing canon rows are not new repetitions. Do not mix presets, dtypes, implementations, or machines under one comparison label.

## Prepare each cluster, after authorization

Use the **same completed team revision** and intended source hashes on Euler and the GPU cluster. Inspect `git status` and preserve current environments before installing. These are future instructions, not commands executed during the context update:

```bash
uv sync --frozen --extra cpu       # Euler CPU checkout
# On the separate NVIDIA GPU checkout:
uv sync --frozen --extra nvgpu
source .venv/bin/activate
hpcagent-bench run-framework --help
```

The host needs the site compiler/OpenBLAS modules (`gcc`, and OpenBLAS discoverable through `pkg-config openblas`) because validation compiles the C reference. Confirm actual module names/versions on each site; no Euler account/partition/modules have been supplied. If `unshare --user true` fails, Yakup's host workflow permits `HPCAGENT_BENCH_GRADING_SEAL=false`; record that setting. Keep student GPU and Euler environments separate, including their Numba caches; GB10 requires ARM-compatible dependencies.

Before submitting on each machine, set a matching ID/preset and a real scratch directory. Use a new ID for the final XL runs and every independent repeat:

```bash
export SEISSOL_RUN_ID=seissol-v1-fp32-S-r01
export SEISSOL_PRESET=S            # switch to XL after validation/memory checks
export HPCAGENT_BENCH_SEEDS_INPUT_DIST=0
export HPCAGENT_BENCH_MEASUREMENT_WARMUP=1
: "${SCRATCH:?set the site scratch directory}"
```

The batch templates below are instructions using the installed harness, not a new measurement implementation. Supply the site's account/partition flags where required. They request ample time but release resources on completion; do not hold an idle interactive allocation. Capture Slurm stdout/stderr, node/compiler/BLAS/Python/package versions, CPU affinity, thread settings, GPU name/VRAM/driver, source hashes, and `uv.lock` hash with each result. The ledger does not snapshot every relevant file (in particular the handwritten Numba source); explicitly archive the reference, initializer, manifest, Numba, naive/current Triton, and experiment sources too.

## Euler: eight-core Numba baseline

Run from the Euler checkout root after environment setup. This deliberately overrides the sample's two 64-core tasks/whole-socket resource policy. Report **one GPU vs eight Euler CPU cores**, including CPU model/socket topology; do not call this a whole-socket comparison unless that is true.

```bash
sbatch --job-name=seissol-cpu --nodes=1 --ntasks=1 --cpus-per-task=8 \
  --hint=nomultithread --mem=48G --time=08:00:00 --no-requeue <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
out="$SCRATCH/seissol/$SEISSOL_RUN_ID/cpu"
mkdir -p "$out"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMBA_NUM_THREADS=8
export OMP_THREAD_LIMIT=8
export NUMBA_CACHE_DIR="$out/numba-cache"
srun --cpu-bind=cores hpcagent-bench run-framework \
  -f numba -b seissol_tensor_contraction -p "$SEISSOL_PRESET" \
  -d fp32-if-allowed -r 20 --timeout 7080 --no-ignore-errors \
  --canon-db "$out/canon.db" --canon-run cpu-numba --ledger-db "$out/ledger.db"
hpcagent-bench run-framework --summarize "$out/canon.db" --canon-run cpu-numba
SBATCH
```

Confirm the allocated affinity contains eight physical cores, within one NUMA domain where possible; investigate a mismatch before accepting numbers. The existing Numba implementation uses `prange` and is a handwritten override. Do not cripple its parallelism to fit the student GPU node. An additional NumPy baseline may use the same harness/resource policy under a separate label; it does not replace Numba.

Wait for completion, inspect failures, and make a consistent SQLite snapshot **with no running writers**, for example on Euler after activating the environment:

```bash
python - <<'PY'
import os
import sqlite3
from pathlib import Path
root = Path(os.environ['SCRATCH']) / 'seissol' / os.environ['SEISSOL_RUN_ID'] / 'cpu'
snapshot = root / 'baseline.db'
if snapshot.exists():
    raise SystemExit('Use a fresh run directory; baseline snapshot already exists')
with sqlite3.connect(root / 'canon.db') as source, sqlite3.connect(snapshot) as target:
    source.backup(target)
PY
```

Transfer that snapshot to the authorized GPU-cluster destination and keep the CPU ledger/raw logs and source archive too. Do not copy a live WAL-mode database as one `.db` file and assume it is complete. Actual hostnames/transfer routes must be confirmed; no SSH configuration changes are needed here.

## Student cluster: correctness, then GPU timings

Use a scheduled GPU allocation for **all** GPU checks. In an authorized allocation after environment activation:

```bash
python -m pytest -q tests/test_seissol_tensor_contraction_triton.py
hpcagent-bench run-framework -f triton -b seissol_tensor_contraction \
  -p S -d fp32-if-allowed -r 3 --no-ignore-errors \
  --canon-db "$SCRATCH/seissol/$SEISSOL_RUN_ID/gpu-check/canon.db" \
  --canon-run gpu-check --ledger-db "$SCRATCH/seissol/$SEISSOL_RUN_ID/gpu-check/ledger.db"
```

After those pass, set `SEISSOL_BASELINE` to the transferred snapshot matching the chosen preset/dtype/source. Submit from the GPU checkout root (the historical course account is `dphpc`; verify remaining quota):

```bash
export SEISSOL_BASELINE=/absolute/path/to/transferred/baseline.db
sbatch -A dphpc --job-name=seissol-gpu --nodes=1 --ntasks=1 \
  --gpus=5060ti:1 --cpus-per-task=3 --mem=48G --time=08:00:00 --no-requeue <<'SBATCH'
#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
out="$SCRATCH/seissol/$SEISSOL_RUN_ID/gpu"
mkdir -p "$out"
[[ ! -e "$out/canon.db" ]]
cp "$SEISSOL_BASELINE" "$out/canon.db"
srun hpcagent-bench run-framework \
  -f triton -b seissol_tensor_contraction -p "$SEISSOL_PRESET" \
  -d fp32-if-allowed -r 20 --timeout 7080 --no-ignore-errors \
  --canon-db "$out/canon.db" --canon-run gpu-triton --ledger-db "$out/ledger.db"
hpcagent-bench run-framework --summarize "$out/canon.db"
hpcagent-bench plot kernel-speedups --canon-db "$out/canon.db" \
  --canon-run cpu-numba --canon-run gpu-triton --canon-columns triton \
  --baseline numba --series-label 'triton=Triton (GPU)' --out "$out/triton_vs_numba.pdf"
hpcagent-bench compare --canon-db "$out/canon.db" \
  --canon-run cpu-numba --canon-run gpu-triton --pair numba:triton --out "$out/triton_vs_numba"
SBATCH
```

The three CPUs here service the GPU run; they are not the CPU baseline. Templates use a longer explicit per-kernel timeout than the `run-framework` default of 200 seconds. A timeout/OOM is a reported failed run, not a reason to silently alter shapes or drop validation. GPU tests/compilation/steady-state runs have not been performed by the context-update task.

## Statistical reporting and final artifacts

`canon.db` holds a median per run/column/kernel/preset/dtype. `compare` and the plot produce per-kernel ratios and cross-kernel summaries; a single canon row cannot reconstruct the 20 raw timings. The retained ledger has `measurements` and `timing_samples` (`host_ms`, `device_ms`), including implementation and validation status. Inspect only successful validated rows, preserve failures separately, and keep timer kinds distinct.

Use the existing `hpcagent_bench.stats.summary.median_ci` for a per-kernel median interval: state confidence level (normally 95%), percentile bootstrap, resamples (default 9999), bootstrap seed (default 0), and outlier policy/dropped count. Report variance with units and retained sample count from the matching raw series; make the filtering policy explicit. A CPU/GPU speedup interval needs uncertainty from both timing distributions; do not pair unrelated samples across machines merely because their indices match. Plan that analysis using existing statistics functions before claiming such an interval.

The built-in geomean CI resamples across kernels and is withheld below six kernels. It is not a CI for one kernel's timing or for arbitrary pooled repetitions. For a five-kernel team study, disclose that limitation rather than inventing error bars. Use independent labeled runs to assess run-to-run stability as well as within-run spread. Agree a practical precision/noise criterion before repeated runs; residual hardware variance does not literally disappear.

Archive exact source/environment/commands, warmup and repetition counts, input and bootstrap seeds, reference-validation logs, raw host/device samples, CPU/GPU identities, precision/actual dimensions, failure statuses, variance and interval definitions, and regenerable plots. Use the shared palette, readable names, y-axis variable/units, one plot per slide, and explicit baseline captions. Keep historical FP64/three-thread/IQR plots distinct from the new Euler/FP32/bootstrap results. Begin the CPU baseline work early; aim to finish within the next week rather than waiting for the congested final weeks.
