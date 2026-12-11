# Slide-ready observations: SeisSol tensor contraction

Measured on RTX 5060 Ti, float64; S batch 1024, M batch 32768; I/Q `(batch,84,9)`. Correctness: 44 tests passed. Speedups below compare optimized Triton with naive Triton. Full details and boundaries: [report](report.md). [Figure PDF](bottlenecks.pdf) / [PNG](bottlenecks.png).

- Naive uses 2 GPU launches; optimized uses 5: initialize flags, build two sparse index lists, stiffness, flux. Our rows are independent; there are no level-by-level ready-flag spin waits.
- Fully dense M: **81.02 → 36.02 ms (2.25x)** for the resident-input call. Original sparse-pattern M: **81.04 → 11.27 ms (7.19x)**. FMA and skipping zeros are already in the optimized version.
- Small sparse S: **61.5% of the traced call has no active GPU kernel/copy**; sparse M: **6.1%**. This measures timeline gaps, not SM utilization or stalls inside kernels. Nsight tracing adds overhead, especially at S.
- Graph replay with fixed GPU buffers reduces sparse S's measured CUDA-event span **0.791 → 0.347 ms (2.28x)** without changing kernel code. This excludes host-device transfers and combines dispatch, buffer reuse and fixed-address effects.
- At original-pattern M, sparse flux costs **4.63 ms (44% of GPU kernel time)**. Dense flux costs **3.49 ms despite 3.375x more arithmetic**. Sparse lanes access components 72 bytes apart; contiguous-output lane mapping is the next kernel experiment. Memory stalls are a hypothesis, not yet a measured percentage.
- At fully dense M, stiffness costs **31.78 ms (90% of GPU kernel time)**. Float64 arithmetic throughput is a likely limit; more unrolling keeps the same amount of work.
- Fresh M input setup costs about **62 ms** for **397 MB** of input, approximately **85% of optimized sparse setup + call**. Including that setup changes sparse M's naive-to-optimized gain from **7.19x to 1.95x**; dense M becomes **1.46x**. These timings exclude output download.
- Next priorities: retain data on GPU across operations; reuse buffers/capture graphs for small cases; improve sparse flux coalescing; obtain Nsight Compute counters before further instruction-level tuning.

Presenter note: a kernel being present on the GPU timeline does not prove its SMs are busy. `ncu` was unavailable on the allocated node's PATH, so do not claim measured warp waiting, occupancy, cache misses, or math-pipeline saturation. The optional CPU output download was profiled separately and is outside the reported comparison boundary.
