# SeisSol cumulative XL ablation protocol

The eight archived Triton implementations run in the order recorded in [sources.tsv](sources.tsv), then in reverse on the same RTX 5060 Ti. The original has FMA disabled in both stages. Every later arm enables stiffness FMA and leaves flux FMA disabled. The chunking arm includes a smaller stiffness tile and a two-warp launch. The four-row arm is compared directly with the single-row blocked arm. The last arm is the archived December 7 combined implementation.

The workload is the official FP32 XL preset with 442,500 order-7 cells, 84 basis entries, nine quantities, and input seed 0. The existing NumPy probe runs 34 cases per arm, including full XL FP32 and smaller FP64, strided, irregular, and tail cases. The repository CLI checks the compiled reference before and after timing. Every run retains 20 host/device sample pairs after one warmup. The existing ordinary-call adapter refreshes resident inputs outside timing. The timed update includes dispatch, allocations, and coefficient packing. Initial allocation and upload, JIT or cache loading, and input refresh are logged separately.

Report ratios of medians within each round and retain all raw samples. The runtime and ratio intervals are within-round 95% percentile bootstrap intervals with 9,999 resamples and seed 0. The ratio interval resamples the baseline and candidate's timing samples independently. The plotted per-variant GPU time is the mean of the two round medians. Per-step time saved is relative to the preceding arm's median in the same round. Sample variance is reported separately for host and device timings.

## Reproduce

Use [revision.txt](revision.txt) to stage a fresh copy of the repository CLI and restore the two framework adapter files from this archived tree. Copy the eight frozen sources and their checksum manifest, plus the archived runner, validation and reporting scripts into a fresh result directory. From the repository root set `out` to that absolute path and run:

```bash
sbatch --parsable --no-requeue --account=dphpc --partition=jobs --gpus=5060ti:1 \
    --cpus-per-task=3 --mem=24G --time=00:50:00 --job-name=seissol-ablation-XL \
    --output="$out/slurm-%j.log" "$out/run.sh" "$out"
PYTHONPATH="$out/tree" .venv/bin/python "$out/report.py" "$out"
```

The second command uses the completed CLI outputs and can run on the login node. The timings are obtained from `hpcagent-bench run-framework` and stored by its canon and ledger options. [Runner](run.sh) · [Environment](env.sh) · [Source hashes](sources.sha256) · [Statistics export](summarize.py) · [Figure script](report.py)
