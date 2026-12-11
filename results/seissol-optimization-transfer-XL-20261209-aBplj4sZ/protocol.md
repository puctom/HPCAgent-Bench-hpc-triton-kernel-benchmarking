# Direct reuse of three SeisSol changes

| Port at the official XL preset | Sole change from the original Triton source |
| --- | --- |
| SeisSol batched GEMM, FP32, 454,500 cells | Reuse the cumulative SeisSol sparse-flux packer byte for byte with one direction. Traverse its packed per-output lists directly over the strided input field. Preserve the 256-output tile, disabled flux FMA, and in-place update. The coefficient pack runs inside every timed call. |
| Row reduction, FP32, 23,169 × 23,169 | Replace the 256-entry reduction tile with 128 entries and launch with two warps, following the fixed setting tested in SeisSol. Keep one program per row and the same reduction structure. |
| Portfolio optimization, FP32, 23,169 assets | Enable FP fusion on the existing covariance matvec, as in the SeisSol stiffness change. Keep the reduction and output stage at their original fusion setting. |

The baseline sources come from the [original-port XL campaign](../dense-port-comparison-XL-20261209-Lk2oWVJE/README.md). The benchmark definitions and CLI adapters are from its isolated HPCAgent-Bench v1.0.5 tree. The sparse packer is copied by the [source generator](make_sources.py) from the [cumulative SeisSol source](../seissol-cumulative-ablation-XL-20261209-0ahjokft/sources/sparseflux.py). All six benchmark sources have recorded SHA-256s. The changes live in this result archive.

Each source passes the seeded S NumPy comparison in FP32 and FP64 before progressing to FP32 XL timings. The CLI validates against the compiled reference before and after timing. Input seed is 0. Each arm retains 20 calls after one warmup on a single scheduled RTX 5060 Ti. At each workload the launch order is original/candidate in round 1 and candidate/original in round 2. Timings cover the resident whole update, including per-call allocation and dispatch. Upload, input restoration, and first-call compilation are outside the timed samples.

The [statistics export](summarize.py) checks the recorded source and uses the standard statistics functions on the ledger. The primary comparisons use GPU-event medians, with host timings retained too. The ratio is the original Triton median divided by the candidate median in the same round. Within-round intervals are 95% percentile bootstrap intervals with 9,999 resamples and seed 0.

## Reproduce

Copy the scripts and archived sources to a fresh output directory. Stage the frozen tree from the original-port XL campaign. Verify the source hashes before submitting.

```bash
sbatch --parsable --no-requeue --account=dphpc --partition=jobs --gpus=5060ti:1 \
  --cpus-per-task=3 --mem=32G --time=00:28:00 --job-name=seissol-transfer-XL \
  --output="$out/slurm-%j.log" "$out/run.sh" "$out"
PYTHONPATH="$out/tree" .venv/bin/python "$out/summarize.py"
```
