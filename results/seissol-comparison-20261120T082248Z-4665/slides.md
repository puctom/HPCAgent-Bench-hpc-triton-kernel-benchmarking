# SeisSol optimization — slide notes

RTX 5060 Ti, float64, S/M/L batches 1,024 / 32,768 / 181,525. [Figures and complete report](report.md).

- Combined preprocessing: **5 → 3 launches**, **6 → 2 allocations** per call.
- Sparse flux now maps adjacent threads to adjacent output components. Metadata is recomputed on GPU; no host readback or hidden coefficient cache.
- Correctness: **52 tests passed** (50 before benchmarking, 52 in follow-up layout coverage), plus every S/M/L benchmark validated against NumPy and the existing oracle.
- dense M, call only: naive **81.05 → 35.86 ms (2.26x)**; optimized is **29.9x over NumPy**, **14.4x over Numba**.
- dense L, call only: naive **448.75 → 197.73 ms (2.27x)**; optimized is **29.1x over NumPy**, **14.5x over Numba**.
- pattern M, call only: naive **81.07 → 8.87 ms (9.14x)**; optimized is **120.6x over NumPy**, **58.4x over Numba**.
- pattern L, call only: naive **448.04 → 47.09 ms (9.51x)**; optimized is **112.2x over NumPy**, **61.9x over Numba**.
- GPU trace: sparse flux **4.63 → 2.43 ms (1.90x)**; stiffness remains about **5.99 ms** at original-pattern M.
- Fixed-buffer graph replay, original-pattern S: **0.627 → 0.327 ms** host-clock in a separate resident-input diagnostic; graph preparation and uploads excluded.
- Separate plots include input setup/copies/transfers; output download is excluded from both scopes. Do not label these host-to-host end-to-end results.
- Prepared CUDA graph replay is available in the same file and measured separately on fixed GPU tensors.
