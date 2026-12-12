# HeCBench miniFE-cuda vs Triton v8 (XL size, RTX 5060 Ti, fp64, 2026-12-02)

HeCBench (github.com/zjin-lcf/HeCBench @ 2f51b88), `src/miniFE-cuda`: CSR matrix (int32), no MPI, built unmodified
with `make ARCH=sm_120 CFLAGS=-O3` (CUDA 12.9). Run: `main -nx 192 -ny 192 -nz 192` (193^3 = 7,189,057 rows, our
XL), 200 CG iterations. Job 7506 (`profiling/tools/minife_cuda_refs.sh run`, see its header). Its matrix has
exactly our NNZ (192,100,033) and its results are identical across runs (assembly on the host).

"Time per iteration" (wall, gettimeofday): 16.57, 16.21, 16.25 ms -> median **16.25 ms**.

| Per CG iteration | HeCBench miniFE-cuda | official miniFE CUDA | Triton v8 |
|---|---:|---:|---:|
| SpMV | 11.66 ms (`matvec_kernel`: CSR, one thread per row, ~210 GB/s) | 5.79 ms (ELL) | 5.87 ms |
| vector updates | 1.21 ms (3 kernels at 0.40 ms) | 1.19 ms | 1.25 ms |
| dots | 0.42 ms | 0.41 ms | 0.01 ms (fused) |
| GPU time | 13.28 ms | 7.39 ms | 7.13 ms |
| wall time | **16.25 ms** | 8.00 ms | **~7.27 ms** |

v8 is **2.2x faster per iteration**. The SpMV explains most of it: one thread per CSR row means the 32 threads of a
warp read 32 rows ~27 nonzeros apart, so every warp-wide load touches up to 32 separate 32-byte sectors (uncoalesced)
-- the same pattern as v0's / the repo SpMV's weakness. The rest is host overhead (~3 ms per iteration idle: each dot
does a synchronous `cudaMemset` + `cudaMemcpy`). Its vector kernels run at the bandwidth limit like everyone's.
