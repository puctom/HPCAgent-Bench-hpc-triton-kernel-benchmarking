# SeisSol Triton follow-up protocol

All experiments start from the archived four-row stiffness kernel from the [previous ablations](../seissol-triton-ablations-20261203/README.md). A fresh source tree pins the same harness revision. The generated sources and SHA-256 list identify every arm. The public entry point is the ordinary in-place update with GPU-resident inputs. The device and host timing brackets include coefficient preparation, scratch allocation and dispatch. Input generation and refresh, first-call compilation, and validation are outside the timed samples. First-call and refresh costs are recorded separately in the setup logs.

1. Combine four-row stiffness and contiguous sparse flux. Screen 64, 128 and 256 cell–quantity entries at two warps, plus 128 at four warps. Compare the existing four-row implementation, its sparse-flux equivalent at 128 entries and two warps, and the screen winner at XL if different.
2. Use the confirmed sparse-flux tile to test selective eight-row stiffness. The fixture identifies 26 disjoint pairings of four-row groups. Each call checks all eight actual coefficient rows for a common prefix before sharing input loads, then continues with each group's original accumulation order. Eleven four-row groups run on their own.
3. Add intermediate compaction to whichever sparse-flux stiffness kernel wins both XL rounds. The pack kernel marks empty rows from the current coefficients. A scan assigns each live row a compact offset within its direction. Stiffness writes only live rows and flux skips the missing contributions. The allocation retains full capacity to handle arbitrary coefficient patterns without reading metadata back to the host.

The L screen covers 90,762 FP32 cells. XL timings cover 442,500 FP32 cells with 84 basis functions and nine quantities. The chunk is 2,560 cells. Each experiment uses seed 0, one warmup and 20 retained calls per CLI run. XL comparisons use two opposite-order rounds on one RTX 5060 Ti. A candidate advances when its validated device median improves in both rounds. The NumPy checks also cover FP64, dense, irregular, zero, strided and changing coefficients, chunk tails, and repeated updates. The CLI validates against the compiled reference. The result exporter checks source identity and sample counts and reports sample variance and median percentile bootstrap 95% intervals with 9,999 resamples and seed 0.

Separate Nsight Systems traces and Nsight Compute counters use L. Compare summed stiffness and flux stage times, registers, local-memory sectors, global load and store sectors, and DRAM bytes. Nsight Compute uses application replay, leaves caches intact, and keeps the clocks unchanged. The diagnostic profiles and the unprofiled whole-call benchmark serve different purposes.

The first session showed a 4.20 ms spread between XL sparse-flux medians. A second allocation adds two reversed-order XL rounds for four-row dense flux, four-row sparse flux and eight-row sparse flux. It keeps the same source hashes, FP32 XL input, warmup and sample counts. It also logs GPU state every 250 ms and records XL Nsight Systems traces for those three arms. The compaction variant already lost both matched XL rounds and is assessed with those timings and its L profiles.

## Work and traffic estimates

Four-row and eight-row stiffness perform the same useful 3,920 × 9 multiply-adds per cell, or 31.22 GFLOP at XL counting a multiply-add as two operations. The fixture predicts 1,461 input-vector loads per full tile for four-row stiffness and 1,200 after eight-row sharing. For flux, dense iteration covers three 84 × 9 × 9 sets of multiply-adds, equivalent to 18.06 GFLOP at XL. Sparse iteration covers three 84 × 24 sets, equivalent to 5.35 GFLOP before slot padding, bookkeeping and the final Q addition. Of this, the 216 live direction–row combinations account for 4.59 GFLOP.

Assuming the whole I field is read once and Q is read and written once, the public arrays account for 4.01 GB at XL. At the prior roofline's nominal 448 GB/s this is 8.96 ms of theoretical DRAM time. A single write and read of the dense temporary would add 8.03 GB if both crossed DRAM. Removing the 36 empty direction–rows reduces the ideal intermediate write volume from 4.01 to 3.44 GB at XL, and can save a similar amount of logical reads. Actual flux reads may reuse a temporary value multiple times. The corresponding theoretical upper saving for one write and read of each removed value at nominal bandwidth is 2.56 ms under the assumption that both pass through DRAM. The 32 MiB L2 and roughly 22 MiB dense per-chunk temporary allow cache reuse, so the hardware counters determine which savings reach DRAM. [Previous roofline](../seissol-blocking-L-20261203/protocol.md)

## Reproduction

From the repository root, copy the scripts and the archived `sources/four.py` into a fresh results directory and stage the pinned tree as in the previous ablation protocol. Copy the same two framework adapter files from the earlier tree. Run the generator, hash the sources, and submit via the same scheduled GPU partition:

```bash
.venv/bin/python "$out/make_sources.py"
(cd "$out" && sha256sum sources/*.py > sources.sha256)
sbatch --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 \
  --mem=24G --time=00:50:00 --job-name=seissol-followup \
  --output="$out/slurm-%j.log" "$out/run.sh" "$out"
```

After the first allocation completes, reproduce the confirmation and plot the results:

```bash
sbatch --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 \
  --mem=24G --time=00:22:00 --job-name=seissol-confirm \
  --output="$out/slurm-%j.log" "$out/confirm.sh" "$out" four tile128w2 eight128w2
# After the confirmation exits
PYTHONPATH=. .venv/bin/python "$out/plot.py" "$out"
```
