# SeisSol Triton comparison at L

Sparse stiffness followed by dense flux completed the FP32 volume update in **10.23–10.28 ms**, **4.77–4.79× faster** than the original port. All five versions passed validation. None executed tensor-core instructions in the profiled calls.

[Runtime plot](runtime.pdf) · [DRAM traffic plot](memory.pdf) · [Timing statistics](whole-summary.csv) · [Per-stage metrics](profile-summary.csv)

| Implementation | Round 1 median [95% CI], ms | Round 2 median [95% CI], ms | DRAM read + written per call, GiB |
| --- | ---: | ---: | ---: |
| Original Triton port | 49.005 [48.998, 49.014] | 49.055 [49.032, 49.073] | 2.814 |
| Original + FMA in stiffness | 48.912 [48.900, 48.931] | 48.847 [48.838, 48.866] | 2.812 |
| FMA + sparse stiffness, dense flux | **10.281 [10.270, 10.286]** | **10.234 [10.223, 10.260]** | 2.209 |
| FMA + sparse stiffness and sparse flux | 11.962 [11.857, 11.991] | 11.733 [11.670, 11.777] | 2.213 |
| Fused sparse stiffness + dense flux | 17.728 [17.716, 17.746] | 17.695 [17.664, 17.727] | 0.689 |

## What limited each implementation

- **FMA alone barely changed runtime.** The stiffness profiler shows roughly 17.29 billion scalar multiplies and 17.29 billion scalar adds in the original becoming 17.29 billion fused multiply-add instructions. Both issued the same number of global-load requests and requested the same number of global-load sectors. The dense stiffness kernel still took about 45 ms and used about 8% of sustained peak DRAM throughput. The data rules out saturated DRAM bandwidth for this stage and does not distinguish the remaining load, indexing, or dependency costs.
- **Skipping stiffness zeros had the largest effect.** The stiffness matrices have 3,920 nonzeros in 21,168 positions. Accounting for issued instructions, including the tail tile, the sparse version cut 17.29 billion dense scalar FMAs to 3.20 billion. The isolated stiffness time fell to 6.56–6.68 ms. It reads about 178 MiB and writes about 774 MiB. Dense flux takes about 3.39 ms and reaches 92.7% of sustained peak DRAM throughput. Stiffness remains the longest stage and flux is the stage closest to saturating external memory bandwidth. Preparing stiffness indices takes about 0.05 ms.
- **Sparse flux reduced arithmetic and scattered access.** The sparse mapping cut executed flux multiplies from 1.85 billion to 0.55 billion. It assigns a single output quantity to a program, so neighboring lanes store results nine FP32 values apart. The resulting global-store sector count is 68.6 million versus 8.58 million for dense flux, exactly 8×. Load sectors rose 1.67×. These are requests counted near the GPU cores, before the DRAM interface. Actual flux DRAM traffic stayed close to 1.28 GiB in both versions. The isolated flux stage grew from 3.39–3.40 to 4.76–4.77 ms and sustained DRAM throughput fell from 92.7% to 62.4%.
- **Fusion reduced DRAM traffic and added on-chip work.** The fused kernel removed the 785.25 MiB intermediate. Physical traffic fell by 68.8% from 2.209 GiB to 0.689 GiB. Whole-call time increased by 72–73% versus sparse stiffness with dense flux. Padding nine real quantities to 16 lanes raised the measured stiffness FMA count to 5.69 billion, about 78% higher. The fused compute kernel used 80 registers per thread and 1 KiB of shared memory per block, with zero spills. Each of the separate compute kernels used 40 registers per thread. The fused machine code contains 55 static barrier instructions, which identify synchronization in the compiled layout without measuring the stall time they contribute. At M the same candidate ran 61–62% slower than its matched control.

The logical stiffness temporary at L is `90,762 × 3 × 84 × 9 × 4` bytes. The 785.25 MiB buffer is written once and read by flux, for 1,570.50 MiB of logical buffer traffic under a one-read assumption. Nsight measures actual DRAM transactions across all buffers. It includes the input and output as well as effects from caches and memory access patterns. Stage times come from independent measurements with preallocated buffers and need not sum to the whole-call time.

## Next experiment

Switch the order to dense flux first and sparse stiffness second. In each direction, `(K @ I) @ star = K @ (I @ star)` algebraically. On the official order-7 pattern, every directional stiffness matrix reads only 56 of the 84 input basis rows. Compute flux only for the rows that can contribute, keep all nine quantities contiguous, and feed those compact results into sparse stiffness. The official input would use a 523.50 MiB temporary, down from 785.25 MiB. That gives a potential 523.50 MiB reduction in logical writes plus reads under the one-read assumption. Flux coefficients, the sparse stiffness access pattern, and FP32 summation order can all affect the outcome. Derive the active rows from the actual coefficient input, validate FP32 and FP64, and measure physical traffic and whole-call time against the current 10.23–10.28 ms control.

## Reproduce the analysis

Slurm job 7451 completed on one NVIDIA RTX 5060 Ti with driver 615.71.09, Triton 3.8.0 and torch 2.14.1+cu132. The workload used the official coefficient pattern, input seed 0, 90,762 elements, 84 basis entries and nine quantities. Each candidate passed 26 NumPy comparisons, including full L FP32 and smaller FP64, strided, irregular, dense, all-zero coefficient cases and repeated updates. The harness compiled-reference checks passed in all ten measured runs. Source hashes verified against the ledger.

Each timing round used one warmup and 20 retained calls. Variant order was reversed in round two. Whole-call times include allocations, index preparation and launches with device-resident input. Bootstrap intervals use 9,999 percentile resamples and seed 0 with all samples retained. The DRAM and instruction counts are from one separate warmed profiled call per variant, with uncontrolled caches. The M comparisons are in the [earlier fusion study](../seissol-sparse-fusion-20261202/README.md).

From the repository root, run:

```bash
run_dir=results/seissol-five-way-L-20261202
PYTHONPATH=. .venv/bin/python "$run_dir/summarize.py" "$run_dir"
PYTHONPATH=. .venv/bin/python "$run_dir/summarize_profiles.py" "$run_dir"
```

[Raw timing ledger](ledger.db) · [Run script](run.sh) · [Exact sources](sources/) · [Slurm log](slurm-7451.log)
