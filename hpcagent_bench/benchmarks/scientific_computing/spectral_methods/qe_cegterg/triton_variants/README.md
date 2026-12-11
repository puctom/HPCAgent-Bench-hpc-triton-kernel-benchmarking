# cegterg (QE block Davidson): Triton variants

A different kind of kernel from vloc_psi_k_acc and vexx_k: the grid work (h_psi: 2 FFTs per vector on a 16³–28³
grid) is small, and the call is a Davidson loop of 10–40 iterations, each with a reduced generalised eigenproblem of
at most nvecx = 4 nvec = 72 and a convergence test that decides on the host what to do next. fp64 only (the manifest
allows nothing else). All numbers: RTX 5060 Ti, `run-framework` with validation, median of 20 calls
(profiling/canon.db, runs `triton-v0` .. `triton-v3`); every variant validates at S, M, L, XL.

| version | what changed | S | M | L | XL |
|---|---|---|---|---|---|
| v0_baseline | the repo's `cegterg_triton.py`: hc / sc / vc and diaghg (Cholesky, inv, eigh, solve) on the GPU via torch.linalg (cuSOLVER); 2 host syncs per iteration for the convergence test | 61.9 ms | 72.0 | 91.7 | 80.8 |
| v1_host | reduced matrices, diaghg, convergence and restart bookkeeping on the host (numpy / LAPACK, as QE's diaghg); the GPU computes only the new rows of hc / sc; one device->host copy per iteration. Iteration cap = the reference's 40 (v0: 20) | 32.2 | 37.5 | 41.8 | 46.1 |
| v2_fused | correction vectors (residual + g_psi + norm + scale) in one kernel; kinetic + gather in one kernel; unscaled inverse FFT with 1/N folded into V(r) | 24.8 | 30.3 | 37.9 | 44.7 |
| v3_lean | h_psi / s_psi write into hpsi / spsi rows directly; W = deeq·vkb precomputed and one addmm_; overlap rows via psi_b @ X^H (cuBLAS op C), one copy to the host | 23.1 | 30.6 | 39.5 | 44.2 |

Speedup v0 -> v2: 2.5x (S), 2.4x (M), 2.4x (L), 1.8x (XL). v3 is a mixed result: 7% faster than v2 at S, equal at M
and XL, 4% slower at L (the conjugate-transpose GEMM orientation / addmm_ is slower for these shapes than the
saved host ops are worth). v2 stays the headline version.

## Where the time goes (Nsight Systems through the harness path)

- **v0:** 1800–2950 kernels and 80–100 host syncs per call; GPU busy only 10–49 ms of a 62–92 ms call. The GPU time
  is cuSOLVER on 16–72-square matrices (`sytrd`, `steqr`, `getrf`, `trsm` ...: eigh / Cholesky / inverse / solve,
  each a chain of tiny kernels) and complex GEMMs (cuBLAS/CUTLASS `Kernel2`, `z884gemm`).
- **v1/v2 at S:** 334 kernels, 4.6 ms of GPU time, numpy diaghg ~0.4 ms per iteration; the rest of the ~25 ms call is
  ~600 CUDA API calls at ~35 µs of Python + launch cost each (~50 ops per Davidson iteration).
- **v2 at XL:** 23.5 ms of GPU time, 18.3 of it in the complex GEMMs: the overlap rows hc[nb1:nend, :nend] =
  hpsi_new^H psi (K = npw = 9171, output at most 18 x 72) and the Ritz updates: QE's own zgemms. Nsight Compute (M):
  the GEMMs keep the FP64 pipe 58% busy on the SMs they occupy, but reach only 41% SM throughput, because an 18 x 72
  output is a few thread blocks (fp64- and occupancy-limited). In v0, cuSOLVER's chains on 16-72-square matrices ran
  at 2.6% SM throughput: pure latency (10 of v0's 22 ms of GPU time at M, gone in v1).

## What is left

S/M: Python overhead per op x ops per iteration x iterations; only fewer ops per iteration (v3), or CUDA graphs of
an iteration's GPU part (shapes change with the number of unconverged vectors, so a few graphs per call) would
remove more. XL: fp64 GEMM throughput (a GPU with full-rate fp64 would change the picture). The FFTs are never the
bottleneck here: 0.2 ms (S) to 3.1 ms (XL) per call.

## Notes

- The repo's v0 caps the Davidson loop at QE's 20 iterations, the reference (`cegterg_numpy.py`) at 40 ("40 lets every
  drawn root converge (slowest draws: 24)"). At the named presets both validate; a fuzzed draw needing more than 20
  would end unconverged in v0. v1–v3 use 40.
- Moving the small eigenproblem to the host follows QE (laxlib's diaghg calls LAPACK zhegv/zhegvx on the CPU unless a
  GPU eigensolver is configured). The repo's library rule asks for CuPy instead of torch.linalg on the GPU; on 72 x 72
  matrices any GPU eigensolver is latency-bound (v0's cuSOLVER chain), so the host is the right place for it.

## Running

```
KERNEL=qe_cegterg VDIR=<this folder> PRESETS="S M L XL" VARIANTS="v0_baseline v3_lean" \
    srun --gpus 5060ti:1 -A dphpc -t 20 bash -l ../../qe_vloc_psi_k_acc/triton_variants/bench.sh
KERNEL=qe_cegterg VDIR=<this folder> PRESETS="S XL" VARIANTS="v3_lean" STEPS="time nsys" \
    srun ... bash -l ../../qe_vloc_psi_k_acc/triton_variants/profile.sh
```
