# SeisSol blocking experiment at L

The control is the exact version 3 source used in job 7545. The official order-7 workload contains 90,762 cells of 84 basis rows and nine quantities. The experiments use FP32 and input seed 0.

| Source | Change |
| --- | --- |
| control.py | One stiffness row per program, one batch-wide temporary, dense flux |
| rows2.py | One row per program in the first direction and pairs of adjacent output rows in the other directions. The pack kernel builds each pair's union from the supplied coefficients and stores both weights per live column. The program loads one field vector per column and updates both accumulators. |
| chunk1024.py | Version 3 stiffness and flux alternate in chunks of 1,024 cells with one reusable temporary and one coefficient pack |
| chunk2048.py | The same schedule with 2,048 cells per chunk |

## Work and traffic estimates

For the official mask there are 3,920 nonzero stiffness coefficients across three directions. Pairing adjacent output rows in directions two and three reduces input-row visits from 3,920 to 2,579 over all three directions. In the paired kernels, an absent coefficient incurs a multiply-add with zero. The total stiffness multiply-adds increase from 3,920 × 9 to 4,472 × 9 per cell before tail padding. This trade is 34.2% fewer requested input rows under the reuse model and 14.1% more stiffness arithmetic. The static estimate counts requested input vectors. Caches, metadata loads, and store behavior affect hardware counters.

Each direction has 24 nonzero flux coefficients and the official stiffness pattern has 56, 77 and 83 nonempty output rows. Counting a multiply and add as two operations and including the final 84 × 9 additions into Q gives about 7.41 GFLOPs of useful work at L. Version 3 computes all 3 × 84 × 9 × 9 flux products per cell, taking the nominal work to 10.18 GFLOPs. The paired variant takes 11.08 GFLOPs. These estimates exclude padded lanes, addressing and metadata work.

The simple streaming model reads each used input row once, reads and writes Q once, and writes and reads the full temporary once. It gives 2.215 GiB and 4.28 nominal FLOP/byte for version 3. With all temporary traffic served on chip, the corresponding figures are 0.682 GiB and 13.91 FLOP/byte. The 1,024- and 2,048-cell scratch buffers are 8.86 and 17.72 MiB. Including the used input and all output rows gives active footprints of 16.73 and 33.47 MiB. Metadata, cache behavior and other GPU activity also use capacity. The job reports 32 MiB of L2.

Using nominal 448 GB/s DRAM bandwidth, the streaming and on-chip-temporary scenarios give estimated DRAM times of 5.31 and 1.63 ms, respectively. The optional 85% bandwidth scenario gives 6.25 and 1.92 ms. A peak of 4,608 FP32 lanes × 2 operations per FMA × 2.57 GHz is about 23.7 TFLOP/s, for estimated compute floors of 0.43 ms for the control and 0.47 ms for the paired variant. The roofline takes the greater compute or DRAM time under each traffic assumption. Measured time additionally reflects cache bandwidth, latency, GPU scheduling and launch overhead. [NVIDIA specifications](https://www.nvidia.com/en-gb/geforce/graphics-cards/50-series/rtx-5060-family/)

## Measurement and reproduction

The existing NumPy probe exercises full L FP32, smaller FP32 and FP64 cases, strided inputs, dense, irregular and zero coefficients, the last-column-only case, and repeated updates. The full L workload crosses each chunk boundary and ends with a partial chunk. The official run-framework CLI uses one warmup and 20 retained whole-call timings per round, with two rounds in opposite order and compiled-reference validation. Allocations, packing and dispatch are timed with GPU-resident data. Compilation, initial transfers and warmup precede retained samples. Both host and device samples are retained. Median intervals use 9,999 bootstrap resamples with percentile intervals and seed 0.

The profiler collects hardware counters on all launches of a separate warmed call, using application replay and no cache flush to retain the producer-consumer access pattern. Profiled kernel durations exclude host gaps and reflect profiling conditions. The control and paired version also have isolated per-launch timings from the existing framework timer. [Nsight Compute application replay](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#application-replay)

Use the repository root and absolute paths for experiment and out. Use a fresh destination for each run.

```bash
mkdir -p "$out/sources" "$out/tree"
cp "$experiment"/{run.sh,probe.py,profile.py,summarize.py,summarize_profiles.py} "$out/"
cp "$experiment"/sources/*.py "$out/sources/"
git archive "$(cat "$experiment/revision.txt")" hpcagent_bench helpers pyproject.toml | tar -x -C "$out/tree"
sbatch --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 --mem=24G --time=00:45:00 --job-name=seissol-L-block --output="$out/slurm-%j.log" "$out/run.sh" "$out" "$out/tree"
PYTHONPATH=. .venv/bin/python "$out/summarize.py" "$out"
PYTHONPATH=. .venv/bin/python "$out/summarize_profiles.py" "$out"
```
