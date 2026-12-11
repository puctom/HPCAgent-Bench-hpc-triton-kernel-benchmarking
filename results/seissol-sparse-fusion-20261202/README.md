# Fusing sparse stiffness and dense flux

The fused candidate passed validation and cut measured DRAM traffic by 67.6%. Its whole-call time increased by 61–62% on the M FP32 benchmark. Keep the two-stage implementation as the current experimental winner.

![Whole-call GPU runtime by round](runtime.png)

| Implementation | Round 1 median [95% CI], ms | Round 2 median [95% CI], ms | DRAM read / written, MiB |
| --- | --- | --- | --- |
| Two stages | 2.185 [2.170, 2.200] | 2.153 [2.137, 2.168] | 221.23 / 179.58 |
| Fused compute stage | 3.516 [3.505, 3.531] | 3.495 [3.489, 3.511] | 80.51 / 49.48 |

Both versions pack the actual nonzero stiffness coefficients on every call. The control then writes a three-direction intermediate of 141.75 MiB and reads it during dense flux. The candidate computes each useful stiffness value once and immediately distributes it to the nine output quantities in the same Triton program. Both use explicit or compiler-generated scalar FMA for stiffness and separate multiplies and adds for flux.

The fused layout uses 16 lanes for nine quantities. The seven padding lanes explain the measured increase from 578,027,520 to 1,027,604,480 scalar FMA thread instructions, exactly a 16/9 ratio. The two control compute kernels needed 40 registers per thread apiece. The fused compute kernel needed 80 registers per thread, zero spills and 1 KiB of shared memory per block. Its machine code contains 55 barrier instructions and shared-memory transfers for exchanging values. That count describes the compiled code and does not quantify time stalled. All measured launches executed zero tensor instructions. The experiment establishes the net effect of this layout. It does not isolate the individual time costs of padding, synchronization, altered parallelism, or register usage. [Fused instructions](fused/1_volume.sass) · [Fused counters](fused-counters.csv) · [Control counters](control-counters.csv)

Job 7449 completed both variants on the same RTX 5060 Ti. The physical GPU differed from the earlier sparse study, so speed ratios above use the newly measured control. Both implementations passed all 26 NumPy comparisons and all four timed runs passed compiled-reference validation. The M maximum absolute discrepancy from NumPy was 0.00006103515625 for both. Source hashes in the ledger matched the frozen candidates.

Timings cover the ordinary GPU-resident call including allocations, index preparation and launches, excluding compilation and host transfers. The official input seed was 0, batch 16,384, basis 84, quantities 9. Both timing rounds used one warmup and 20 retained calls, with reverse variant order in round two. Intervals are within-round percentile bootstrap intervals with 9,999 resamples and seed 0. Physical DRAM counts sum all launches over one separate warmed call per variant with uncontrolled caches. The plot and statistics can be regenerated from the repo root with `PYTHONPATH=. .venv/bin/python results/seissol-sparse-fusion-20261202/summarize.py results/seissol-sparse-fusion-20261202`. [Whole-call statistics and variance](whole-summary.csv) · [Raw timing ledger](ledger.db) · [Candidate](sources/fused.py)
