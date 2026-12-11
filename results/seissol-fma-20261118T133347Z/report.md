**SeisSol tensor contraction: measured FMA optimization**

The retained change enables fused multiply-add only in `_stiffness`. The original layout, float64 arithmetic, two kernel launches, temporary buffer, and in-place `Q += ...` update remain. `_flux` is unchanged. Local PTX inspection confirms `fma.rn.f64` instructions; this does not select TF32 or reduce operand precision.

GPU: NVIDIA GeForce RTX 5060 Ti, 16 GB; node `studgpu-node01.inf.ethz.ch`; GPU UUID `GPU-424afe07-7fe0-fb51-c3a8-bcf8f37453a6`; Slurm job 4436. PyTorch 2.14.1+cu132, Triton 3.8.0, NumPy 2.5.3, driver 615.71.09. These are host-venv measurements; no final project container run was performed.

Inputs use the repository generator, float64, order 7, 84 basis functions, 9 quantities, and 3 directions. `I` and `Q` have shape `(batch, 84, 9)`.

| Preset | Batch | Baseline (ms) | Optimized (ms) | Speedup |
|---|---:|---:|---:|---:|
| S | 1024 | 2.722 | 1.447 | 1.88x |
| M | 32768 | 80.949 | 40.433 | 2.00x |

Timings are medians pooled over 40 retained CUDA-event samples per version and preset: two runs of 20, with one discarded warmup per run. Order: baseline, optimized, optimized, baseline; S then M in each phase. Both versions ran in one allocation on the same physical GPU. The existing `run-framework` / `Framework.measure` pipeline was used unchanged. JIT compilation and input generation/copy setup precede timing. The timed bracket covers the complete Triton function call, including both kernels, its temporary allocation, and synchronization/launch gaps; these are not isolated `_stiffness` timings. Raw host-clock samples are also retained.

Before timing each version, `tests/test_seissol_tensor_contraction_triton.py` passed all 14 NumPy checks: batches 1/3/17 in float32 and float64, contiguous and strided inputs, two consecutive in-place updates, unchanged read-only operands, plus contiguous float64 S and M. The repository tolerances are unchanged: float64 rtol=1e-9, atol=1e-11; float32 rtol=1e-3, atol=1e-5. All eight framework measurements passed compiled-reference validation before and after timed calls. L/XL and float32 performance were not measured.

Validation commands (inside the scheduled allocation):

```bash
.venv/bin/python -m pytest -q tests/test_seissol_tensor_contraction_triton.py
.venv/bin/python .scratch/dla-cli.py run-framework -f triton -b seissol_tensor_contraction -p S -d float64 -r 20 -t 300 --no-ignore-errors --canon-run <phase> --canon-db <run>/canon.db --ledger-db <run>/ledger.db
```

The same command was run with `-p M`. Exact sequencing is in `run.sh`; it reads the experiment directory from `.scratch/seissol-opt-current`, which currently names this directory. Its exit trap restores `optimized_triton.py`. The allocation command was:

```bash
srun --gpus=5060ti:1 -A dphpc --cpus-per-task=3 --mem=16G --time=00:15:00 --job-name=seissol-fma bash results/seissol-fma-20261118T133347Z/run.sh
```

Baseline SHA256: `00734cf571490bc8d618f561aef98342e2bc0d7c055e439932b6b8ee9be52c9c`. Optimized SHA256: `77844a24b4a5f183a8b3efa96907573db80bfc31290d3554033110cf536a8ce3`. Both sources are preserved here, and `ledger.db` stores exact source contents and raw timing samples. `measurements.json` exports every sample and its metadata; `summary.json` contains unrounded aggregate results. `correctness_test.py` preserves the test source. `environment.log` identifies the GPU and software.

An earlier 16-row/16-entry tiled reduction was correct but roughly three times slower and was rejected. Its measurements and source variants are preserved in the sibling experiment linked by `metadata.json` (`previous_experiment`). No autotuning was used.

Next experiment: profile the stiffness and flux stages separately before changing the layout or attempting to remove the temporary buffer. Keep this FMA version as the next comparison baseline.
