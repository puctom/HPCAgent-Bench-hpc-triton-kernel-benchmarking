# Final SeisSol comparison

Retained: the original naive Triton implementation and one adaptive optimized implementation. The optimized version detects fully dense coefficient matrices and chooses dense FMA or indexed sparse computation independently for each stage on the GPU. Index preparation, detection, allocations, and launches inside the function are all timed. Float64 arithmetic is preserved.

The controlled dense experiment replaces only kDivM/star with standard-normal arrays from default_rng(321), leaving generated I/Q unchanged. Dense coefficients are 100% nonzero; original stiffness/star densities are 18.52%/29.63%. Input hashes match across implementations and rounds within each mode/preset. The official initializer and manifest were not changed.

| Coefficients | Preset | NumPy CPU (ms) | Numba CPU (ms) | Naive GPU (ms) | Optimized GPU (ms) | GPU speedup |
|---|---|---:|---:|---:|---:|---:|
| dense | S | 23.420 | 16.439 | 2.814 | 1.724 | 1.632x |
| dense | M | 1075.091 | 520.757 | 81.030 | 35.938 | 2.255x |
| pattern | S | 27.441 | 19.015 | 2.784 | 0.943 | 2.952x |
| pattern | M | 1077.270 | 524.096 | 80.991 | 11.299 | 7.168x |

The table and plot use synchronized host-clock whole-call medians for every backend. CUDA-event medians are also in runtimes.csv. Each cell pools 40 retained samples: two rounds of 20 after one discarded warmup per round. Compilation, input generation/copies/transfers, and validation are excluded. IQR bars show sample spread, not confidence intervals. Presets S/M have batch 1024/32768 and I/Q shapes (batch,84,9), float64.

CPU: Intel Xeon E5-2680 v4, three BLAS/OpenMP/Numba threads. GPU: RTX 5060 Ti, 16 GB. CPU/GPU comparisons use different hardware and GPU-resident inputs, so they are not hardware-normalized speedups. All runs used the host venv, not a final project container.

The adaptive version is within 1% of the fastest tested dense-M candidate on CUDA-event timing and preserves the sparse-case gain. It adds detection overhead at small S, where the specialized dense-FMA implementation is faster. All candidate timings remain in candidates.csv; the retained combination balances both coefficient modes rather than claiming universal optimality.

Validation: 44 cases passed through the two retained import paths, covering float32/float64, strided inputs, dense/original/all-zero coefficients, repeated updates, unchanged input operands, and S/M. All 56 accepted timing invocations also passed independent NumPy checks plus the harness compiled-reference checks before/after timing. Two plot tests and the Ruff/format/shell/diff checks passed. Tolerances are unchanged.

Numba retries resolved a stale shared cache and an OpenMP-before-fork failure by using a private cache and an independent precheck process. Failed attempts remain logged and contribute no timings. The initial adaptive candidate failed compilation; adaptive_v2 passed and is retained.

Plot tools found: hpcagent_bench/stats/plot.py and docs/plotting.md. The absolute-runtime figure uses the shared palette/style.save via hpcagent_bench/stats/figures/runtime_comparison.py.

Artifacts: [PNG](runtimes.png), [PDF](runtimes.pdf), [plotted CSV](runtimes.csv), [candidate CSV](candidates.csv), [raw samples](samples.csv), ledger.db (exact sources and timing metadata), frozen sources/, and archive/ (removed exploratory versions/helpers). selected.json identifies the retained source hashes. Earlier raw-result directories are preserved.

Regenerate:

```bash
.venv/bin/python experiments/seissol_tensor_contraction/plot.py results/seissol-final-20261118T143656Z
```

For fresh benchmarks, use the cleaned run.sh documented in experiments/seissol_tensor_contraction/README.md. Experimental GPU orchestration and successful CPU retry scripts are preserved here. All allocations have ended; the cluster course policy required a GPU reservation even for the CPU follow-up. No commits were made.
