# SeisSol warp-local fusion at FP32 XL

The unchanged [December 9 combined scalar implementation](sources/columnruns.py) is the control. The [fused source](sources/fused.py) retains the live coefficient packing, four-row and pair-prefix reuse, consecutive-column traversal, FP32 stiffness FMA, and separate flux multiplies and adds. Fusion makes each program own four output basis rows in all three directions for 12 cells. A group is shared across directions so the program can write Q once. Each of four warps carries three complete nine-quantity cells and five idle lanes. Warp shuffles supply the quantities used by the packed sparse flux stage. The host makes two packing launches and one fused update launch. FP64 and other basis/quantity shapes dispatch to the archived two-stage path.

The column-run control can group rows across directions and flatten cell–quantity positions across a whole chunk. Its 173 chunks use 348 Triton launches including both packing launches. Fusion changes those scheduling choices as well as removing scratch. This comparison measures the net effect of the mapping. It cannot attribute the time delta to any single design change.

Both arms run seed 0, order seven, 442,500 cells, FP32 on one RTX 5060 Ti. The existing NumPy probe covers a full XL update and smaller cases including changed coefficients, strided arrays, repeated updates and FP64. The repository CLI validates against the compiled reference, warms up once and retains 20 host and GPU-event samples per arm per round. The first round runs the control first and the second reverses the order. Timed ordinary calls include allocations, packing and dispatch with resident inputs. Initial transfer, first call and refresh are outside the timing bracket. Bootstrap intervals use 9,999 percentile resamples with seed 0 independently within each round.

Nsight Systems captures a separate full XL update per implementation, including the packing and compute launches. The full-XL Nsight Compute pass uses the same physical GPU in a second allocation. It uses application replay and leaves cache state and clocks under application control. Counter totals sum the captured update's launches. These profiles are separate from the CLI timing rounds.

For reproduction, stage the revision and the two archived framework adapter files from the cumulative XL experiment in a fresh directory. Copy the runner, probe, profiling and summary scripts and their sources. Rebuild the candidate with `make_fused.py` and verify both files against `sources.sha256`. Submit from the repository root.

```bash
sbatch --parsable --no-requeue --account=dphpc --partition=jobs --gpus=5060ti:1 \
  --cpus-per-task=3 --mem=24G --time=00:32:00 --job-name=seissol-fusion-XL \
  --output="$out/slurm-%j.log" "$out/run.sh" "$out"
```

The timing job exported the two timelines. Submit the separate XL counter pass after the timing allocation has finished, using the Blackwell-capable Nsight Compute installed on the compute node.

```bash
sbatch --parsable --no-requeue --account=dphpc --partition=jobs --nodelist=studgpu-node01 \
  --gpus=5060ti:1 --cpus-per-task=3 --mem=24G --time=00:16:00 \
  --job-name=seissol-fusion-NCU --output="$out/slurm-%j.log" "$out/counters.sh" "$out"
PYTHONPATH="$out/tree" .venv/bin/python "$out/summarize.py" "$out"
PYTHONPATH="$out/tree" .venv/bin/python "$out/compare_timings.py"
```
