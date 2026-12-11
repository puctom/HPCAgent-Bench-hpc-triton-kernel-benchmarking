# SeisSol mapping experiments at L

The control is the archived four-row, sparse-flux Triton winner with 2,560-cell chunks. Each variant changes one mapping and runs against the same control. The workload uses the official L preset with 90,762 cells, 84 basis functions, nine quantities, FP32 and input seed 0.

1. **Shared stiffness columns.** Replace the four-row and pair prefixes with one ascending union of live columns per four-row group. Store row membership in four bits and load the field once per union entry. Mask the coefficient reads and accumulator updates. The compiled code can issue a multiply-add before choosing the active accumulators.
2. **Fixed-pattern flux.** Check all three current star masks during the existing packing launch. On an exact match, load one tile of nine-quantity rows and gather the two or three contributing quantities per output from that tile. Read current coefficient values directly and hold output quantities adjacent in the tile. The generic sparse computation handles changed masks, including changes at the same device address.
3. **Tiled scratch.** Store the full intermediate as direction, cell tile, basis row, cell within tile, and quantity. The tile contains 16 cells, which changes the spacing between adjacent cells’ stiffness stores from 756 to nine FP32 values for a fixed row within the tile. The flux kernel reads that layout directly. The last chunk is padded to a multiple of 16 cells in scratch.

The [prior roofline model](../seissol-triton-followup-20261203/protocol.md) distinguishes useful sparse arithmetic from executed work and logical intermediate traffic from DRAM transactions. The L contraction has 3.202 billion useful stiffness multiply-adds. The union model changes field-vector visits from 1,461 to 1,156 per complete stiffness tile. Executing four multiply-adds at every visit would issue the equivalent of 4,624 row terms against 3,920 useful terms per field entry. Fixed-pattern flux changes access and control overhead for the same useful terms. Tiled scratch changes the layout of the same logical data. Its 90,762-cell workload has six padding cells in the last chunk.

Each variant gets two matched timing rounds with order reversed within the comparison. The runner tests the union first, fixed-pattern flux second, and tiled scratch third. Each CLI run retains 20 GPU-event and host samples after one explicit warmup. The timed ordinary call includes scratch allocation, preparation and dispatch. Inputs are GPU-resident before timing. The NumPy probe checks full L FP32 as well as smaller FP64, changing sparsity, strides, dense and zero inputs, and repeated updates. The CLI validates against the compiled reference. There is no sample filtering. Median intervals use 9,999 percentile bootstrap resamples and seed 0, with sample variance recorded separately.

Separate Nsight Systems traces record the summed stage times within 20 L updates. Nsight Compute collects hardware counters for one L update per variant using application replay. The stage diagnostics and the unprofiled whole-update timings have different timing boundaries.

## Reproduction

Reuse the same pinned tree and two framework adapters as in the [previous protocol](../seissol-triton-followup-20261203/protocol.md). Stage the scripts and `sources/winner.py` in a fresh results directory. From the repository root:

```bash
.venv/bin/python "$out/make_sources.py"
(cd "$out" && sha256sum sources/*.py > sources.sha256)
sbatch --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 \
    --mem=24G --time=00:34:00 --job-name=seissol-mapping-L \
    --output="$out/slurm-%j.log" "$out/run.sh" "$out"
```
