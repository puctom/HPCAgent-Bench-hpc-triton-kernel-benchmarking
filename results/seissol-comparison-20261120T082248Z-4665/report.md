# SeisSol optimized S/M/L comparison

One optimized implementation is retained beside the unchanged naive port. NumPy and the repository's hand-written parallel Numba baseline are unchanged and were freshly measured for every size and coefficient mode.

| Timing boundary | Runtime PDF | Speedup PDF | Speedup PDF |
|---|---|---|---|
| Call only | [Runtime](runtimes.pdf) | [Over NumPy](speedup_numpy.pdf) | [Over Numba](speedup_numba.pdf) |
| Input setup + call | [Runtime](runtimes_with_setup.pdf) | [Over NumPy](speedup_numpy_with_setup.pdf) | [Over Numba](speedup_numba_with_setup.pdf) |

Matching PNGs are available beside every PDF. [All runtimes](runtimes.csv) · [Speedups](speedups.csv) · [Individual samples](samples.csv) · [Source hashes](sources.json).

## What changed

- Combined density detection and both sparse-index packing operations into one GPU kernel, eliminating flag initialization and atomic flag updates. Five launches become three.
- Combined metadata into one allocation. Six per-call tensor allocations become two, including the contraction temporary.
- Mapped adjacent sparse-flux lanes to adjacent output components. Each direction uses its actual maximum sparse-list length with masked padding, preserving arbitrary sparse and dense coefficients.
- Added explicit `prepare(Q, I, kDivM, star)` in the same optimized file for CUDA graph replay on fixed device tensors. It retains GPU work buffers through capture, leaves Q unchanged during preparation, and observes changes to input contents on replay. No hidden cache or pointer-based coefficient assumptions.
- Retained the existing dense FMA path and sparse stiffness implementation. The previous profile showed dense stiffness near the same effective FP64 throughput with dense and sparse coefficients; the useful gains here come from sparse flux and dispatch overhead.

The primary four-implementation plots use the ordinary kernel entry, including its allocations and metadata rebuild. They do not substitute graph timings. Removing harness input transfers would require a different data-lifetime contract; the prepared mode supports resident application data separately.

## Method and validation

S/M/L batch sizes are 1,024 / 32,768 / 181,525 from the manifest, all order 7, I/Q `(batch,84,9)`, float64. `pattern` uses the original repository initializer; `dense` changes only the shared coefficients to `default_rng(321)` standard-normal values. The official initializer and manifest are unchanged.

The CPU baselines use three threads on the allocated host; the GPU is an NVIDIA GeForce RTX 5060 Ti. Exact hardware, driver, UUID and host are in [environment.log](environment.log). Both rounds ran under one scheduled allocation.

**50 correctness tests passed before benchmarking**, covering float32/64, strided arrays, irregular sparsity, zeros, repeated in-place updates, S/M, and graph replay after changing inputs/coefficient density. Each benchmark case, including L and both coefficient modes, also passed a direct NumPy comparison before measurement and the existing `Test.run` oracle validation on first/later calls. The setup-inclusive measurement validates before and after its retained samples. See [tests.log](tests.log) and per-case logs.

A follow-up **52-case GPU suite passed**, adding graph replay on strided tensors at batch 5 for both float32 and float64. See [followup-tests.log](followup-tests.log). The four plotting tests also passed: [plot-tests.log](plot-tests.log).

The existing `Test.run`, `Framework.measure`, and ledger are reused without modifying timers or ledger tooling. Each table cell pools two rounds of 20 retained host-clock samples; the implementation order is reversed in round two. Warmup and compilation are excluded. Runtime whiskers show the interquartile range, not confidence intervals. Speedups are ratios of medians, baseline divided by implementation. GPU CUDA-event samples are preserved separately.

- `call`: input setup/transfers and output download are excluded; kernel allocations, metadata work and synchronization are included.
- `setup_and_call`: fresh input setup/copies/transfers and the call are included for every implementation; CPU input generation and output download are excluded.

These are CPU/GPU runtime comparisons with explicit boundaries, not hardware-normalized gains. The setup-inclusive results are not full host-to-host round-trip timings. Scopes were measured independently; subtracting their medians is not an exact transfer decomposition.

## Resident-input call

Milliseconds, median of 40 samples per cell.

| Coefficients | Size | NumPy | Numba | Naive Triton | Optimized Triton | Over NumPy | Over Numba | Over naive |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fully dense | S | 22.300 | 18.848 | 2.789 | 1.487 | 15.00x | 12.67x | 1.88x |
| Fully dense | M | 1073.252 | 517.630 | 81.048 | 35.858 | 29.93x | 14.44x | 2.26x |
| Fully dense | L | 5761.486 | 2868.082 | 448.751 | 197.730 | 29.14x | 14.51x | 2.27x |
| Original pattern | S | 24.231 | 18.710 | 2.794 | 0.627 | 38.64x | 29.84x | 4.46x |
| Original pattern | M | 1069.454 | 517.346 | 81.075 | 8.866 | 120.63x | 58.35x | 9.14x |
| Original pattern | L | 5281.478 | 2912.837 | 448.039 | 47.088 | 112.16x | 61.86x | 9.51x |

## Input setup + call

Milliseconds, median of 40 samples per cell.

| Coefficients | Size | NumPy | Numba | Naive Triton | Optimized Triton | Over NumPy | Over Numba | Over naive |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fully dense | S | 25.146 | 17.801 | 5.207 | 3.914 | 6.42x | 4.55x | 1.33x |
| Fully dense | M | 1207.864 | 656.646 | 142.801 | 97.604 | 12.38x | 6.73x | 1.46x |
| Fully dense | L | 5320.912 | 3613.371 | 787.865 | 536.129 | 9.92x | 6.74x | 1.47x |
| Original pattern | S | 26.287 | 17.501 | 5.220 | 3.061 | 8.59x | 5.72x | 1.71x |
| Original pattern | M | 1207.567 | 654.032 | 142.900 | 70.621 | 17.10x | 9.26x | 2.02x |
| Original pattern | L | 5323.756 | 3612.058 | 787.476 | 385.770 | 13.80x | 9.36x | 2.04x |

## Comparison with the previous optimized file

This separate selection check used the same GPU, 3 warmups and 20 host-clock samples per implementation. Both versions passed NumPy validation before timing. Sources, samples and logs are preserved under [optimization-check](optimization-check/).

| Coefficients | Size | Previous optimized, ms | New optimized, ms | Speedup |
|---|---|---:|---:|---:|
| dense | S | 1.631 | 1.434 | 1.14x |
| dense | M | 35.999 | 35.859 | 1.00x |
| pattern | S | 0.860 | 0.563 | 1.53x |
| pattern | M | 11.288 | 8.856 | 1.27x |

Dense M's small difference is not evidence of a meaningful improvement; the useful gains are in the sparse path and small-call overhead.

## Prepared CUDA graph diagnostic

20 retained samples after 3 warmups per case, measured separately. Q reset is synchronized outside both timing brackets. Graph preparation, input upload and output download are excluded. Inputs remain at fixed GPU addresses; coefficients are still repacked on every replay. These numbers are not included in the four-implementation plots. Exact graph hardware: [prepared-environment.log](prepared-environment.log).

| Coefficients | Size | Graph host-clock, ms | Graph CUDA-event span, ms |
|---|---|---:|---:|
| dense | S | 1.191 | 1.159 |
| dense | M | 35.672 | 35.636 |
| dense | L | 197.645 | 197.588 |
| pattern | S | 0.327 | 0.295 |
| pattern | M | 8.533 | 8.499 |
| pattern | L | 47.042 | 47.008 |

## Updated GPU trace

Three warmed original-pattern M calls show 3 kernels per call. Median body durations: _pack 0.0148 ms, _stiffness 5.9899 ms, _flux 2.4328 ms. The previous sparse flux body was 4.629 ms: the new mapping is about 1.90x faster at this stage. Combined preprocessing takes about 15 microseconds of GPU execution, up from about 3 microseconds across the previous three preprocessing kernels; the reduction in dispatch overhead and the faster flux stage outweigh that cost.

The trace records kernel presence, not SM utilization. No Nsight Compute counters were collected, so cache efficiency and internal stall percentages remain unmeasured. Raw `.nsys-rep`, SQLite export and [trace analysis](trace-analysis.json) are preserved.

No commits or pushes were made. Earlier raw results are preserved. The active optimized source and all three baseline sources match the frozen files measured here.
