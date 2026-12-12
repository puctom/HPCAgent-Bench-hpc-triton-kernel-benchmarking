# CUDA miniFE codes used as references for minife

Third-party code, not part of this repo: `profiling/tools/minife_cuda_refs.sh build DIR` clones both at the commits
below and applies our patches. Only the patches are kept here.

| Code | Source | Commit | Changes |
|---|---|---|---|
| Official miniFE, CUDA version | https://github.com/Mantevo/miniFE (`cuda/`) | `c79e0f7` | `miniFE_sm120.patch`, `miniFE_nompi_Makefile.patch` |
| HeCBench miniFE-cuda | https://github.com/zjin-lcf/HeCBench (`src/miniFE-cuda`) | `2f51b88` | none |

## Patches

- `miniFE_sm120.patch`: port of `cuda/src` to the RTX 5060 Ti (sm_120) and CUDA 12.9: `-gencode` for compute_120,
  NVTX3 headers (`nvtx3/nvToolsExt.h`, no `-lnvToolsExt`), `__shfl` -> `__shfl_sync`, and `__syncwarp()` between the steps of the warp-synchronous dot
  reductions (required since Volta's independent thread scheduling). No change to the algorithm.
- `miniFE_nompi_Makefile.patch`: applied to a copy `cuda/src_nompi` of the patched `cuda/src`. Builds without MPI
  (`g++` instead of `mpicxx`, no `-DHAVE_MPI`, no `-DMATVEC_OVERLAP`): the cluster's OpenMPI does not start under
  srun. We run one process on one GPU.

HeCBench is built unmodified with `make ARCH=sm_120 CFLAGS=-O3`. Both need nvcc >= 12.8 for sm_120 (module cuda/12.9).

## Runs

Both at our XL size: `-nx 192 -ny 192 -nz 192` = 193^3 = 7,189,057 rows, 200 CG iterations, fp64. Their own
"Time per iteration" (wall clock) is compared with minife's time per CG iteration (call median / iterations).

- `profiling/minife/reference_{official,hecbench}_cuda/`: 3 runs each + one Nsight Systems run (per-kernel times).
- `profiling/minife/rigorous/{official,hecbench}/`: 10 and 5 runs.

Differences to keep in mind: official miniFE stores the matrix as ELL and assembles it on the GPU with atomic adds
(NNZ 194,104,539 vs our 192,100,033 from the Dirichlet-row handling; results vary slightly between runs); HeCBench
uses CSR assembled on the host (same NNZ as ours, identical results across runs).
