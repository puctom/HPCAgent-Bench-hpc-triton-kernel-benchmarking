# SeisSol tensor contraction variants

Each variant is a standalone source file under
[`variants/`](../../hpcagent_bench/benchmarks/scientific_computing/dense_linear_algebra/seissol_tensor_contraction/variants/).
They are compared independently; the runner restores the production kernel afterward.

| File | Change |
|---|---|
| `original.py` | Original port with FMA disabled in both stages. |
| `current_fma.py` | Current production version: FMA in stiffness only. Comparison baseline. |
| `flux_fma.py` | Enable FMA in flux too. |
| `split_accumulators.py` | Use independent even/odd accumulators in stiffness. |
| `unroll4.py` | Partially unroll the stiffness loop by four. |
| `fused.py` | Fuse both stages, using packed quantity rows and register/shared-memory gathers instead of a global temporary. Stiffness uses explicit FMA; flux keeps separate multiply/add. |
| `sparse_stiffness.py` | Pack actual nonzero stiffness indices on the GPU every call; skip zero arithmetic in stiffness. |
| `sparse_both.py` | Pack both coefficient matrices every call and skip zero arithmetic in both stages. |

The first four candidates start from `current_fma.py`; none combines the other initial candidates.
The two sparsity candidates are measured in a separate experiment below.
All load coefficients from the inputs and support dense coefficients as well as the generator's sparse matrices.

From the repository root, using the existing environment:

```bash
srun --gpus=5060ti:1 -A dphpc --cpus-per-task=3 --mem=16G --time=00:30:00 --job-name=seissol-variants bash experiments/seissol_tensor_contraction/run.sh
```

The script temporarily stages each source at the normal Triton implementation path so the unchanged
`run-framework` CLI and teammate's ledger capture exactly the code that ran. Avoid editing that implementation
while the job runs. Its exit trap restores the entry source, including on handled interruption.

Before timing each variant, the runners execute the current NumPy checks (now 22): float32/float64, batches 1/3/17,
contiguous/strided inputs, dense coefficients, two consecutive in-place updates, unchanged read-only operands,
all-zero coefficient matrices, and float64 S/M. The original comparison below used 18 checks before the zero cases
were added. The repository tolerances are unchanged. A candidate whose tests fail is preserved with its
error log and skipped for timing.

Passing variants are measured with the existing `run-framework` harness at float64 S (`batch=1024`) and
M (`batch=32768`), with shapes `(batch, 84, 9)`. There are two rounds of 20 retained samples, reversing the
variant order in the second round. Each measurement discards the configured warmup (currently one).
Compilation/validation and input setup are outside the retained timing samples. CUDA-event measurements
cover the full Triton call, including allocation and synchronization/launch gaps, rather than an isolated stage.

Every run creates a unique `results/seissol-variants-<UTC timestamp>-<job id>/` containing frozen source copies
and hashes, the test and runner source, environment information, per-variant test/timing logs, `status.tsv`,
`canon.db`, and `ledger.db`. The ledger retains both CUDA-event and host-clock samples and exact measured sources.
`.scratch/seissol-variants-current` names the latest run directory. Generated databases stay outside Git.

## Measured comparison

RTX 5060 Ti, float64; pooled CUDA-event medians from 40 samples per cell (two rounds of 20).
Speedups below compare against the current stiffness-FMA version measured in the same allocation.

| Variant | S (ms) | M (ms) | S vs current | M vs current |
|---|---:|---:|---:|---:|
| `original` | 2.870 | 85.908 | 0.527x | 0.500x |
| `current_fma` | 1.513 | 42.913 | 1.000x | 1.000x |
| `flux_fma` | 1.382 | 38.262 | 1.094x | 1.122x |
| `split_accumulators` | 1.523 | 43.036 | 0.993x | 0.997x |
| `unroll4` | 1.508 | 42.558 | 1.004x | 1.008x |
| `fused` | 1.511 | 42.438 | 1.001x | 1.011x |

All six variants passed 18 NumPy checks each (108 total), and all 24 framework measurements validated.
The current production implementation was restored; no new candidate was promoted or combined.

`flux_fma` shows the clearest improvement. Changes of around 1% in `unroll4` and `fused` need more evidence
before treating them as useful gains. The split-accumulator version is slightly slower.

[Full report](../../results/seissol-variants-20261118T135439Z-4442/report.md) · [CSV](../../results/seissol-variants-20261118T135439Z-4442/comparison.csv) · [Raw JSON](../../results/seissol-variants-20261118T135439Z-4442/measurements.json)

The report links frozen source copies; the ledger retains exact measured source and all raw timing samples.
The saved `summarize.py` in that results directory regenerates its table and CSV.

The GPU model matches the earlier experiment, but this allocation used a different physical card.
Use the freshly measured controls above for comparisons rather than mixing timings across sessions.

## Runtime sparsity experiment

Both variants compact actual coefficients on the GPU on every call; preprocessing is timed.
Dense and all-zero matrices remain supported. The measured gains below use the repository generator's sparse matrices.

```bash
srun --gpus=5060ti:1 -A dphpc --cpus-per-task=3 --mem=16G --time=00:25:00 --job-name=seissol-sparse bash experiments/seissol_tensor_contraction/run_sparse.sh
```

Fresh RTX 5060 Ti float64 measurements; 40 retained CUDA-event samples per cell:

| Variant | S (ms) | M (ms) | S vs current | M vs current |
|---|---:|---:|---:|---:|
| `current_fma` | 1.450 | 40.421 | 1.000x | 1.000x |
| `flux_fma` | 1.326 | 36.027 | 1.093x | 1.122x |
| `sparse_stiffness` | 0.745 | 14.239 | 1.946x | 2.839x |
| `sparse_both` | 0.744 | 11.151 | 1.949x | 3.625x |

All four versions passed 22 NumPy checks each (88 total), and all 16 framework measurements validated.
The sparsity variants retain FP64 arithmetic, rebuild their index lists each call, and preserve the existing signature and in-place output.
Production was restored; neither was promoted.

Stage diagnostics measured M stiffness at 32.30 ms for current, 31.96 ms for unroll4, and 32.42 ms for split_accumulators.
Both alternatives used 40 registers/thread versus 30 for current, with no spills. All retain essentially the same FP64 work.
The fixture has only 3,920 live stiffness coefficients out of 21,168; the new indexing removes arithmetic on the zeros.

[Measured explanation and report](../../results/seissol-sparse-20261118T141209Z-4446/report.md) · [CSV](../../results/seissol-sparse-20261118T141209Z-4446/comparison.csv) · [Stage diagnostics](../../results/seissol-sparse-20261118T141209Z-4446/diagnostics.json)

`run_sparse.sh` also runs `diagnose.py` using the existing Framework.measure timer on preallocated stage buffers.
Stage samples, register/spill counts, and generated PTX are preserved beside the end-to-end timing results.
