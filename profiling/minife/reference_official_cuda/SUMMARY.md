# Official miniFE CUDA vs Triton v8 (XL size, RTX 5060 Ti, fp64, 2026-12-02)

Official version: github.com/Mantevo/miniFE @ c79e0f7, `cuda/`, ELL matrix, int32 indices, fp64. Ported to sm_120
(`profiling/tools/minife_refs/miniFE_sm120.patch`: CUDA 12.9, NVTX3, `__shfl_sync`, `__syncwarp` in the
warp-synchronous dot reductions) and built without MPI (`miniFE_nompi_Makefile.patch`; the cluster's OpenMPI
cannot start under srun). Run: `miniFE.x -nx 192 -ny 192 -nz 192` = 193^3 = 7,189,057 rows (our XL), 200 CG
iterations (tolerance = machine epsilon). Job 7503 (`profiling/tools/minife_cuda_refs.sh run`, see its header):
3 timed runs + 1 nsys run (`kernels_cuda_gpu_kern_sum.csv`).

miniFE's "Time per iteration" (wall clock, gettimeofday, includes its 2 host syncs per iteration):
7.998, 7.998, 7.994 ms (nsys run 8.047 ms). Its per-operation timers do not wait for the GPU (all GPU time shows up
as "DOT"), so the per-kernel split comes from nsys.

| Per CG iteration | official miniFE CUDA | Triton v8 |
|---|---:|---:|
| SpMV | 5.79 ms (`matvec_ell_kernel`, ELL, ~423 GB/s) | 5.87 ms (`spmv_dot_kernel`, CSR + fused p.Ap) |
| vector updates | 1.19 ms (3 x `waxpby` at 0.40 ms) | 1.25 ms (`update_xr` 0.82 + `update_p` 0.44) |
| dots | 0.41 ms (2 x (dot 0.20 + final reduce + memset)) | 0.01 ms (fused; only the partial sums) |
| GPU time | 7.39 ms | 7.13 ms |
| wall time | **8.00 ms** | **~7.27 ms** (timing check 754.2 ms per call minus ~20 ms one-off setup, / 101) |

v8 is ~1.10x faster per CG iteration than the official miniFE CUDA version. miniFE's ELL SpMV is 1.4% faster than
ours (ELL needs no row_offsets: 57 MB less per SpMV); v8 wins on the fused dots (-0.40 ms) and on host overhead
(GPU idle ~0.27 ms per iteration vs ~0.6 ms: miniFE's dot does a memset, an async copy and an event sync).

Caveats: different driver program (miniFE assembles the matrix itself; its NNZ 194,104,539 vs our 192,100,033 from
the Dirichlet-row handling, ~1%); per-iteration comparison because miniFE runs 200 iterations and our call ~101.
miniFE's results differ between runs (residual from iteration ~40 on): its GPU assembly sums element contributions
with atomic adds in a varying order, so A and b differ by rounding, and CG at tolerance = epsilon amplifies that.
Not a timing issue.
