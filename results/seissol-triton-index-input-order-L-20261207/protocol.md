# SeisSol L ablations for stiffness indexing, input layout, and program ordering

Compare each change with the byte-identical 16-cell tiled-scratch winner from the prior [L mapping experiment](../seissol-triton-mapping-L-20261203/README.md). Run the experiments in order and evaluate the evidence from each before choosing the next implementation details. Use the official FP32 L workload with seed 0, 90,762 cells, 84 basis functions and nine quantities. Each matched comparison uses one physical RTX 5060 Ti, two rounds with reversed order, one warmup and 20 retained whole-update calls for each implementation per round. Ordinary calls include allocation, coefficient packing, and dispatch. The harness refreshes GPU-resident inputs outside the timer.

Validate candidate and control against NumPy before timing. The 34 comparisons cover full L FP32, small FP64, strided inputs, dense and altered sparsity, repeated updates, and tail cases. The HPCAgent-Bench CLI also validates against the compiled reference. Keep all raw samples in the ledger and export median, sample variance and 95% percentile bootstrap intervals with 9,999 resamples and seed 0. Nsight Systems summarises 20 separately profiled updates. Nsight Compute collects one separately profiled update per variant with application replay. Use ordinary unprofiled CLI time to decide whether an optimization improves the update.

## Roofline assumptions

The [previous roofline model](../seissol-triton-followup-20261203/protocol.md) gives 3.202 billion useful FP32 stiffness FMAs and 0.549 billion useful flux multiply-add pairs at L. Counting two FLOPs each gives about 7.50 GFLOP, excluding the final addition into Q and overhead. With 1.445 GiB of measured DRAM traffic for tiled scratch, the corresponding useful arithmetic intensity is about 4.84 FLOP/byte. At nominal 448 GB/s the measured traffic corresponds to an estimated 3.46 ms DRAM floor, or 4.07 ms under an assumed 85% bandwidth scenario. Use these as bounds for that traffic scenario. Dependencies, issued instructions and access patterns inside the memory hierarchy also affect execution.

The first candidate compresses four consecutive nonzero column indices to one encoded entry. Each lane still performs the same field loads and FP32 or FP64 accumulation in the same order. The packer reads the current sparsity each call and restricts each encoded run to one of the existing four-row, pair or single-row segments.

The second candidate copies I into basis-major order for each chunk. Stiffness reads consecutive cell–quantity entries for every column and keeps the same sparse traversal. It packs all 84 basis entries to preserve direct addressing on arbitrary masks. The pack adds 36 launches and a buffer of 7.38 MiB. A full L pack reads and writes 274.46 MB each in logical field bytes. That is an estimated 1.23 ms at nominal bandwidth if every extra byte reaches DRAM. The pack can replace the original stiffness reads and its output can stay in cache, so the physical traffic delta is measured.

The third candidate keeps the original input and interleaves two adjacent cell–quantity tiles across the same 63 stiffness row groups. The control visits all groups for one tile before advancing to the next tile. Two divides the tile counts of both the 2,560-cell chunks and the 1,162-cell tail, so grouped indexing reduces to constant division on L. A separate final-group calculation covers batches with odd tile counts. The candidate changes the potential reuse distance between programs while preserving the number of programs, all scalar operations, and both tensor layouts.

The initial CLI results for column runs and grouped ordering pointed in the opposite direction to their stiffness trace timings. The confirmation reuses the exact validated sources in one new allocation and measures control, column runs, and grouped order, then reverses that order. It uses the same CLI protocol with compiled-reference validation and records the existing NumPy checks after comparing source bytes.

## Reproduction

The pinned source revision, framework adapters, exact candidates, logs, source checksums, timing databases and profiler outputs are archived per experiment. Set `out` to an absolute staged experiment directory and `variant` to the candidate's source stem. Use a fresh directory for each run.

```bash
root="$PWD/results/seissol-triton-index-input-order-L-20261207"
(cd "$out" && sha256sum sources/*.py > sources.sha256)
sbatch --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 \
    --mem=24G --time=00:18:00 --job-name=seissol-ablation-L \
    --output="$out/slurm-%j.log" "$root/run.sh" "$out" "$variant"
bash "$root/plot.sh" "$out" "$variant" "Candidate label"
```
