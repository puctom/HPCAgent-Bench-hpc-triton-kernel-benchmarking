# Stiffness tile and warp sweep at L

The experiment sweeps 64, 128 and 256 flattened cell-and-quantity entries per stiffness program, each with 2 and 4 warps. All six variants use the 2,048-cell chunk schedule from job 7546. Flux keeps its original 256-entry tile and default warp setting. The coefficient pack and allocation boundaries follow the previous chunked experiment. The 256-entry, 4-warp variant reproduces the previous default explicitly.

The source base is archived at ../seissol-blocking-L-20261203/sources/chunk2048.py. The actual measured sources and their hashes are in sources/ and sources.sha256. The isolated tree starts at the revision recorded in revision.txt. The official generator, reference, manifest and harness are preserved in tree/.

Each candidate passes 30 NumPy comparisons before timing, including full L FP32, smaller FP64, strided, dense, irregular, zero and last-column coefficients, repeated updates and input immutability. The benchmark CLI also checks against the compiled reference before and after timing. Whole-call measurements use GPU-resident inputs, FP32, L, 90,762 cells, input seed 0, one warmup, and 20 retained calls. Round 1 visits 64/2, 64/4, 128/2, 128/4, 256/2 and 256/4. Round 2 reverses that order. Allocations, metadata packing, all 45 chunk pairs and dispatch are inside the timing boundary. Initial transfers, first compilation and warmup are excluded from retained samples. Both host and device raw samples are retained in ledger.db.

The tile changes the number of programs and the padding at the last cell/quantity tile. The official sparse arithmetic and dataflow are otherwise the same. Smaller blocks may alter scheduling, cache behavior, load instructions and padding. The winning configuration is selected by the mean of the two per-round device medians. Each median interval is a 95% percentile bootstrap interval with 9,999 resamples and seed 0. Variance is reported with all samples retained. The comparison is exploratory at L. Selection and estimation use the same sweep samples.

## Reproduce

Set experiment and out to absolute paths. Use a fresh output directory for each run, from the repository root.

```bash
mkdir -p "$out/sources" "$out/tree"
cp "$experiment"/{run.sh,probe.py,summarize.py} "$out/"
cp "$experiment"/sources/*.py "$out/sources/"
git archive "$(cat "$experiment/revision.txt")" hpcagent_bench helpers pyproject.toml | tar -x -C "$out/tree"
sbatch --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 --mem=24G --time=00:40:00 --job-name=seissol-L-tune --output="$out/slurm-%j.log" "$out/run.sh" "$out" "$out/tree"
PYTHONPATH=. .venv/bin/python "$out/summarize.py" "$out"
```
