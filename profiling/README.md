# Optimization record: sparse CG kernels (Triton)

Everything the final DPHPC report needs about how the CG-family kernels were optimized: every version's
benchmark, its profile, and why the next version was written. Kernels: `minife`, `sgs_pcg` (later `cg`).
Target preset: **XL**. Baseline to beat: Numba on one AMD EPYC 9654 socket (team handoff, 2026-12-01).

This folder is tracked by git on purpose (`results/` is gitignored). `profiling/.gitignore` un-ignores
`canon.db` and `*/logs/*.log` and keeps large raw Nsight reports out.

## Layout

| Path | What |
|---|---|
| `canon.db` | every benchmark median, written by the CLI; run label `triton-<version>`, baseline run `cpu-numba` |
| `tools/bench.sh` | benchmark one or more `<kernel>:<version>[:<preset>]` through the CLI, validated |
| `tools/` (to come) | `profile_kernel.py` (torch.profiler breakdown), Nsight helpers, `plot.py` |
| `<kernel>/LOG.md` | lab notebook: one entry per version (profile finding -> change -> result) |
| `<kernel>/logs/` | raw CLI output of each benchmark run, with date / commit / node / GPU header |
| `<kernel>/profiles/` | per version and preset: torch.profiler JSON + `.md` summary, Nsight text summaries |
| `<kernel>/plots/` | version comparison, time breakdown, Markdown tables |

Raw `.ncu-rep` / `.nsys-rep` files go to `results/<kernel>_profile/` (ignored); the summary that cites
them goes here.

## Rules

1. **One file per version.** `<kernel>_triton_vN_<name>.py` next to the kernel; `<kernel>_triton.py` lists
   all versions and re-exports `GRADED`. `<KERNEL>_TRITON_VERSION=<version>` overrides it (bench.sh
   does this), so any old version can be re-benchmarked without editing files. Never edit a version
   after it has been benchmarked; fix forward in a new version.
2. **Version docstring**, every time: *Changes vs vN-1* / *Why* (the profile numbers that motivated it,
   with the file they are in) / *Result* (XL time vs vN-1 and vs Numba) / *Triton notes* (limitations hit).
3. **One shared CSR SpMV** (+ dots, fused updates) in `hpcagent_bench/support/helpers/sparse/triton_csr.py`,
   imported by all CG kernels we optimize; upstream `TritonSpMV` stays untouched. A helper function a
   benchmarked version uses is never changed: add a new variant (`spmv_v2`, ...) instead.
4. **Profile first.** Each new version starts from a profile of the current best one (torch.profiler for
   the kernel-time breakdown and host gaps; Nsight Systems for the timeline; Nsight Compute for achieved
   bandwidth / occupancy of the hot kernel). Kernel-only: inputs already on the GPU.
5. **Benchmark validated** through the CLI (`tools/bench.sh`), so `hpcagent-bench compare` and
   `plot kernel-speedups` work. These numbers are the report's numbers (the cluster is too busy to rerun
   everything at the end), so each log records date, commit, node and GPU.
6. **One GPU job per iteration**, batched (benchmark + profile), smallest `-t`, asked for before submitting.

## Per-version loop

1. Profile the current best version (M for iteration, XL to confirm) and note the bottleneck in `LOG.md`.
2. Write `vN+1` + its docstring; add it to `VERSIONS` in `<kernel>_triton.py`; login-node import check.
3. One GPU job: `RUNS="<kernel>:<vN+1>:S <kernel>:<vN+1>:XL" bash profiling/tools/bench.sh` + profile.
4. Fill in the docstring's *Result*, the `LOG.md` entry, the plots; if better, set `GRADED = <vN+1>`.

## Comparing

```sh
hpcagent-bench compare --canon-db profiling/canon.db --canon-run cpu-numba --canon-run triton-v1_x \
    --pair numba:triton --out profiling/<kernel>/plots/v1_vs_numba
hpcagent-bench plot kernel-speedups --canon-db profiling/canon.db --canon-run cpu-numba \
    --canon-run triton-v1_x --canon-columns triton --baseline numba --out profiling/<kernel>/plots/v1.pdf
```
