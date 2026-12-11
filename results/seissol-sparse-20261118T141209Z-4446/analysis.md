
**Why the earlier changes gave little speedup**

At M, the dense stiffness stage evaluates 6,242,697,216 valid-output FP64 multiply-accumulates. Partial unrolling and two accumulators preserve this work count; splitting also requires combining the partial sums. They change scheduling and register use rather than removing the dominant arithmetic.

| Stiffness variant | M stage median (ms) | Registers/thread | Spills |
|---|---:|---:|---:|
| current_fma | 32.298 | 30 | 0 |
| unroll4 | 31.962 | 40 | 0 |
| split_accumulators | 32.425 | 40 | 0 |

These stage measurements use preallocated arrays with the existing Framework.measure CUDA-event timer (20 retained samples after one warmup). Setup resets Q outside each event bracket. They omit the whole-call allocation/setup overhead and should not be added as exact reconstructions of the CLI timings. Raw stage samples and compiled PTX are preserved in diagnostics.json and the per-stage .ptx files.

Hardware reports 36 SMs, compute capability 12.0. NVIDIA lists only 2 FP64 arithmetic results per SM per clock for compute capability 12.x in its [native arithmetic throughput table](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html). The unchanged arithmetic count and nearly unchanged measured stage times are consistent with FP64 throughput limiting performance. This is an inference; pipeline-utilization counters were not collected.

The earlier fused version preserves the large arithmetic count. Its cached FP64 assembly also uses 2,048 bytes of shared scratch and contains 18 static bar.sync instructions for gathers, adding synchronization costs. That observation is preserved in fused-assembly-observation.json and fused-cached.ptx. It does not quantify dynamic synchronization time.

**Why runtime sparsity makes a larger difference**

The order-7 fixture contains 3,920 nonzero stiffness coefficients out of 21,168 (18.52%). Packing the actual input coefficients and assigning one coefficient row to each program reduces the valid-output stiffness multiply-accumulates to 1,156,055,040 at M: 5.4 times fewer. Each directional star matrix contains 24 nonzeros out of 81, allowing the second version to skip work in flux too.

Both variants build nonzero index lists on the GPU on every call. Packing, allocation, and all kernel launches are inside the whole-call measurement; there is no cached matrix pattern or host-side index extraction. Input values and sparsity can change between calls. Dense inputs remain supported and passed tests, but the large speedup is measured on the generator's sparse coefficients; no dense-input performance gain is claimed. Finite operands follow the reference input contract.

The best new version improves M by 3.625x against current_fma and 3.231x against flux_fma, both remeasured in this allocation. It improves S by 1.949x against current_fma. Indexing, memory traffic, and launch costs keep the whole-call speedup below the arithmetic reduction.

Production remains the stiffness-FMA version. No new candidate was promoted. The separate sources are sparse_stiffness.py and sparse_both.py in the benchmark variants directory; frozen copies here correspond to the exact measured hashes.
