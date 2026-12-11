# SeisSol GPU profile — 20 November 2026

The next opportunities depend on the workload: input transfers dominate setup plus call at M, host dispatch gaps matter at S, and sparse flux is the most promising remaining kernel rewrite. Neither implementation has the dependency-level spin waiting found in the teammate's sparse triangular solver.

[Slide bullets](slides.md) · [Figure PNG](bottlenecks.png) · [Figure PDF](bottlenecks.pdf) · [Timing CSV](summary.csv) · [Trace phases CSV](trace-phases.csv)

## Scope and validation

Profiled the existing naive and adaptive optimized SeisSol implementations without changing either source. Frozen copies and SHA-256 hashes are in [sources.json](sources.json). The optimized hash is `e3ee77c233eaf11032fb2d40036bf176cfdeece2db0d678f1583ef6952fe2706`; naive is `00734cf571490bc8d618f561aef98342e2bc0d7c055e439932b6b8ee9be52c9c`.

Before measurement, **44 correctness cases passed** against the NumPy reference, including float32/64, strided inputs, all-zero operators, dense operators, repeated updates, and S/M float64. See [tests.log](tests.log). The diagnostic checks each measured case and graph replay against NumPy using the manifest tolerances as well.

Hardware: one NVIDIA GeForce RTX 5060 Ti, 16 GB, driver 615.71.09, `studgpu-node01`, under a scheduled Slurm allocation with three CPU cores. Nsight Systems 2026.3.2.476. Allocation released when profiling finished. See [environment.log](environment.log).

Inputs are float64 with I/Q shape `(batch,84,9)`: S batch 1024, M batch 32768. `pattern` uses the repository generator unchanged; `dense` replaces only kDivM/star with `default_rng(321)` standard-normal values. The category is dense linear algebra, but the original generated coefficient matrices contain many zeros.

## Measurements and boundaries

Untraced timings reuse the repository's `Framework.build_call` / `Framework.measure`, with 3 warmups and 20 retained samples per case. All numbers below are median synchronized host-clock milliseconds, with compilation and NumPy validation excluded. Speedups compare optimized Triton to naive Triton, not NumPy or Numba.

- **Call** matches the earlier runtime plot: inputs already copied to GPU; includes allocations and launches inside the implementation and final synchronization.
- **Setup + call** puts the actual harness `before_each()` inside the same timer, including fresh GPU input copies. It excludes CPU input generation and output download.
- CUDA-event timing arrays are also retained. An event span around multiple launches can include gaps between them; it is not the sum of kernel body durations.

| Coefficients | Preset | Naive call | Optimized call | Call speedup | Naive setup + call | Optimized setup + call | Setup + call speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| Fully dense | S | 2.744 | 1.616 | 1.70x | 5.099 | 3.965 | 1.29x |
| Original sparse pattern | S | 2.744 | 0.843 | 3.26x | 5.106 | 3.205 | 1.59x |
| Fully dense | M | 81.020 | 36.016 | 2.25x | 142.729 | 97.655 | 1.46x |
| Original sparse pattern | M | 81.038 | 11.272 | 7.19x | 142.753 | 73.060 | 1.95x |

[measurements.json](measurements.json) preserves every retained timing sample; [summary.json](summary.json) contains medians. The NumPy/Numba comparison remains in the [previous report](../seissol-final-20261118T143656Z/report.md); CPU baselines were not remeasured in this GPU profiling pass.

## Where time goes

Five Nsight Systems traces capture three warmed iterations each. NVTX marks input setup, call, and an optional output download separately. GPU coverage is the union of kernel/copy intervals clipped to the matching host range, avoiding overlap double-counting. The analysis is in [analyze.py](analyze.py), with raw [trace-analysis.json](trace-analysis.json) and SQLite exports alongside each `.nsys-rep`.

| Optimized case | Traced call, ms | GPU kernel bodies, ms | Call time with no kernel/copy active | Stiffness body, ms | Flux body, ms |
|---|---:|---:|---:|---:|---:|
| Fully dense S | 1.652 | 1.113 | 32.6% | 0.999 | 0.111 |
| Original sparse S | 0.914 | 0.348 | 61.5% | 0.203 | 0.142 |
| Fully dense M | 35.977 | 35.275 | 1.9% | 31.779 | 3.494 |
| Original sparse M | 11.327 | 10.619 | 6.1% | 5.987 | 4.629 |

Entries are medians over three traced iterations and do not necessarily add exactly. Trace overhead changes small-call timing; use the untraced table for runtime comparisons. **Kernel presence on the timeline is not SM utilization.** A resident kernel can still stall on memory or arithmetic dependencies. CPU time inside `cudaDeviceSynchronize` overlaps the GPU doing useful work; counting all of it as wasted waiting would be incorrect.

### Input transfers limit setup plus call at M

Each M setup copies four arrays totaling **396,533,016 bytes**: I and Q are about 198 MB each; kDivM/star together are only about 171 KB. Nsight measures approximately **61 ms of H2D copying**, about 6.5 GB/s. Full setup is about 62 ms. This accounts for approximately **85%** of optimized original-pattern setup plus call, and **63%** for fully dense coefficients. The earlier call-only speedups exclude these transfers.

Keeping only the tiny coefficient matrices resident will barely change transfer cost. Reusing I/Q on the device across application operations is the larger opportunity. The benchmark already hands device tensors to `kernel`; changing the entry implementation cannot remove copies performed earlier by the harness.

The diagnostic also measures a separate `Q.cpu().numpy()` download: approximately **149 ms host time** for the original-pattern M output (198 MB), including about **138 ms GPU copy time**. This is outside both timing columns above and outside the earlier scored call. It matters only if the application requires immediate CPU output. The cause of the low download rate was not isolated; pinned preallocated host buffers and NUMA placement merit a separate transfer experiment.

### Five launches and buffer handling limit small cases

Naive has two compute launches. Optimized has five launches: flag initialization, two coefficient-index packing kernels, stiffness, and flux. It creates six tensors per call through PyTorch's allocator; the trace does not imply six `cudaMalloc` calls.

The three preprocessing kernels total only about **3 microseconds of actual GPU execution**. Their associated Python dispatch and buffer handling cost more at S. Median summed CUDA launch API durations are about 75 microseconds for five launches in sparse S; that excludes the rest of Python/Triton dispatch, so it does not account for the full timeline gap.

A measured graph replay using fixed device buffers, unchanged kernel code, and the same correctness check gives:

| Optimized case | Current call CUDA-event span, ms | Graph + fixed buffers CUDA-event span, ms |
|---|---:|---:|
| Original sparse S | 0.791 | 0.347 |
| Fully dense S | 1.568 | 1.147 |
| Original sparse M | 11.195 | 10.719 |
| Fully dense M | 35.922 | 35.514 |

For sparse S this is a **2.28x measured diagnostic improvement**. It combines graph replay, fixed addresses and buffer reuse; it does not isolate launch overhead alone, and it excludes H2D copies. Q is reset outside the CUDA-event bracket. Graph host-clock timings can include waiting for that asynchronous reset, so the graph comparison deliberately uses CUDA events. This prototype is diagnostic, not a change to the production entry point.

### Sparse flux is the best current kernel target

At original-pattern M, flux takes **4.629 ms**, about **44%** of total GPU kernel time. Fully dense flux takes only **3.494 ms**, although sparse flux performs about **3.375x fewer multiply-adds** (198 million versus 669 million).

The sparse path holds output component p fixed while adjacent lanes vary over `(batch,k)`. With nine float64 components, consecutive lanes load/store addresses **72 bytes apart**. Each sparse term also needs an index load before its coefficient/data addresses can be formed. The dense branch places adjacent output components in adjacent lanes instead. Poor coalescing and dependent loads are therefore specific source-based suspects, not measured warp-stall percentages.

A first candidate is to map lanes over contiguous `(batch,k,p)` outputs and use short padded sparse lists per `(direction,p)`, masking unused slots. This trades a little padded work for contiguous Q access and fewer irregular operations. A generic implementation must derive its bounds from the actual coefficients and retain dense, zero, and strided-input behavior; it cannot assume every input has the generator's pattern.

Even eliminating flux entirely would cap original-pattern M resident-call improvement at roughly **1.7x**; with fresh input setup included, the upper bound is only about **7%**. This makes data residency the higher-priority application change.

### Dense stiffness performs most of the arithmetic

At fully dense M, stiffness takes **31.779 ms**, about **90%** of GPU kernel time. It executes about 6.243 billion float64 FMAs. Skipping original-pattern zeros reduces this to 1.156 billion FMAs (5.4x less), with stiffness dropping to 5.987 ms. The corresponding effective rates are both around 0.39 TFLOP/s.

This is consistent with a double-precision throughput limit, but is not hardware-counter proof. NVIDIA documents much lower native FP64 than FP32 instruction throughput on compute capability 12.x in its [arithmetic throughput table](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#arithmetic-instructions). Unrolling and split accumulators preserve the arithmetic count, transfer cost, and sparse flux access pattern. They help only if instruction issue or dependency latency is the actual limit; these profiles do not establish that condition. Do not promise a large gain from more unrolling or reduced precision.

## Next experiments, in priority order

1. **For application time: retain I/Q and intermediates on the GPU.** Measure a realistic sequence of dependent calls with one initial upload and one final download, separately from the unchanged benchmark contract. Consider pinned asynchronous transfers/overlap for independent batches if host input is unavoidable.
2. **For small S: prepared buffers plus CUDA graph replay.** The diagnostic already demonstrates headroom. Keep coefficient metadata and scratch buffers in an explicit prepared context when coefficients are stable; do not add a hidden cache keyed only by tensor address. Verify mutations, stream ordering, repeated updates, and capture validity.
3. **For a kernel-only improvement: change sparse flux lane mapping.** Test contiguous outputs and short padded sparse lists, retaining the current stiffness stage. Compare stage and whole-call times at both S/M and both coefficient modes.
4. **Then investigate tiling/fusion.** Reuse I/coefficient tiles across several stiffness rows, or fuse a limited stiffness/flux tile to reduce the 3x-Q temporary (about 595 MB at M). Both can raise register pressure and duplicate work; measure rather than assume a gain. Dense FP64 tiling cannot remove the arithmetic throughput ceiling.
5. **Collect hardware counters before choosing further micro-optimizations.** Needed: achieved memory throughput, memory transaction efficiency, FP64 issue rate, occupancy, and scheduler stall reasons for `_stiffness` and `_flux`. Counters would distinguish bandwidth, dependent-load latency, math-pipeline pressure, and register/occupancy limitations.

## Profiling limits and artifacts

Nsight Compute (`ncu`) was unavailable on the allocated GPU node's PATH; no hardware-counter profile was collected. The available login-node binary was an older version. See [ncu.log](ncu.log) and [ncu-status.txt](ncu-status.txt). Consequently, there is no measured cache hit rate, occupancy, SM utilization, or internal memory-wait percentage. NVIDIA's [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) describes the counter-level analysis needed for those claims.

The teammate's NaN-sentinel optimization removes dependency polling from a triangular solve. Our flag values only choose dense or sparse algorithms after packing; rows do not spin waiting for another row. There is no equivalent per-level ready-flag round trip to eliminate here.

[run.sh](run.sh) records the actual cluster commands; [profile_gpu.py](profile_gpu.py) is the executed diagnostic. A reusable copy is at `experiments/seissol_tensor_contraction/profile_gpu.py`. Analysis and plotting reuse the existing measurement adapter and repository plotting style. No ledger tools or benchmark timers were modified. Use a new result directory with frozen `sources/{naive,optimized}.py` for a rerun; preserve this directory's raw results.
