# Combined Triton optimizations at XL

The benchmark uses the official 442,500-cell XL preset at order 7 with 84 basis functions, nine quantities, FP32, and seed 0. The four frozen sources run on one RTX 5060 Ti in a single Slurm allocation. Each variant passes the existing 34-case NumPy probe before any timing. The probe includes full XL FP32, smaller FP64, dense and changed sparsity, strided inputs, repeated updates, and chunk tails. Every CLI run also checks the compiled reference.

| Variant | Archived source |
| --- | --- |
| Original dense port | [Exact source from the prior XL comparison](../seissol-original-vs-winner-XL-20261203/sources/original.py) |
| Previous XL winner | [Four-row stiffness with contiguous sparse flux](../seissol-original-vs-winner-XL-20261203/sources/winner.py) |
| Tiled scratch | [Prior L control with a 16-cell scratch layout](../seissol-triton-index-input-order-L-20261207/runs/sources/control.py) |
| Combined stack | [Tiled scratch with runs of four stiffness columns](../seissol-triton-index-input-order-L-20261207/runs/sources/columnruns.py) |

Both new variants retain sparse stiffness, 2,560-cell chunks, a 128-entry stiffness tile with two warps, shared input loads across four rows, and sparse flux. The tiled scratch variant isolates the layout change and the combined variant adds the column-run encoding. This is an ordinary-call comparison. Allocation, coefficient packing, and dispatch are inside the timed call. Setup logs record upload, first call including JIT or cache loading, and first ordinary bound call separately. Input refresh occurs outside the timing bracket.

The first round runs original, previous winner, tiled, and combined. The second round reverses that order. Each run uses one explicit warmup and 20 retained host and GPU timings. Report event medians, within-round 95% percentile bootstrap intervals with 9,999 resamples and seed 0, and sample variance. Preserve every retained sample. Calculate total speedup from paired medians within each round and use the ratio of the two variants' across-round medians for an overall number.

The [existing roofline](../seissol-triton-followup-20261203/protocol.md) estimates about 4.01 GB of compulsory XL input and output array traffic under one full read of I plus one read and write of Q. At nominal 448 GB/s that is 8.96 ms of theoretical DRAM time. With 3,920 nonzero stiffness entries and 72 nonzero flux coefficients across the three directions, the sparse update does about 36.6 GFLOP of useful multiply-add work at XL. These hypotheses use the same arithmetic and change access patterns or index instructions.

## Reproduction

The pinned revision and SHA-256 hashes identify the measured sources. The experiment uses the archived CLI framework adapters and benchmark source. Run the following from the repository root with a newly staged results directory.

```bash
sbatch --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 \
    --mem=24G --time=00:30:00 --job-name=seissol-combined-XL \
    --output="$out/slurm-%j.log" "$out/run.sh" "$out"
bash "$out/report.sh"
```

The report script generates standard CLI figures and comparisons from a copy of canon with variant series names. The measured canon and ledger retain the original CLI records.
