# CPU baseline canon.db handoff

This is a copy/export of validated HPCAgent-Bench 1.0.5 XL measurements, using
the original database schema (user_version 40). No measurements were rerun.

* `cpu-numba`: repeat1 of each of 40 successful kernels, 20 retained calls each.
* `cpu-numba-repeat2`: repeat2 of those same kernels, another 20 calls each.
* Column `numba`, preset `XL`, original precision, timestamps, hardware and
  validation metadata are preserved. `reps_ms` retains all 1600 per-call samples.

The default baseline is the first series for every kernel, selected by run
number rather than runtime. There is no pooled median or interval. Filter to
one run per column when plotting; the sample GPU script already requests
`cpu-numba` and `gpu-triton` explicitly. To examine the second CPU series,
use `--canon-run cpu-numba-repeat2` instead of `--canon-run cpu-numba`.

```bash
hpcagent-bench run-framework --summarize canon.db --canon-run cpu-numba
hpcagent-bench run-framework --summarize canon.db --canon-run cpu-numba-repeat2
```

`handoff.json` maps every exported row to its original job, run, source canon
row, archive location, saved uncertainty and precision notes. The archived
evidence is `experiments/numba_baselines/published/2026-12-01/evidence.tar.gz`.
`build.py` rebuilds this file from that verified publication using standard
Python and SQLite; pass a fresh output directory to avoid replacing artifacts.

Important comparison details:

* All runs used 48 physical cores on one socket and the child clock. Most CPUs
  were EPYC 9654; the SeisSol batched-GEMM pilot used EPYC 7742.
* `ls3df_scf` and `edge_laplacian` succeeded in FP64 after FP32 failures.
  Compare them to FP64 GPU measurements. The unchanged sample GPU script's
  `fp32-if-allowed` selector would choose FP32 for them, so these cases require
  an explicit matching-precision GPU invocation.
* FFT3D uses the documented local Numba/SciPy FFT recovery baseline, rather
  than the original generated direct DFT. The source is in the evidence archive.
* `lu_solver` has no runnable v1.0.5 benchmark definition and no fabricated row.
* Within-series confidence intervals do not describe all variation between
  processes: CFD, GEM and LavaMD had median shifts of about 26–38%.

Use XL on the GPU too, and match the measured source, actual dimensions and
precision. For the sample GPU script, choose a fresh `WORK` directory: it only
copies `BASELINE` if its working canon.db does not already exist. Send the
database together with these notes so the recovery cases remain identifiable.

Rebuild from the repository root:

```bash
python3 experiments/numba_baselines/published/2026-12-01/handoff/build.py --published experiments/numba_baselines/published/2026-12-01 --out /tmp/new-canon-handoff
```
