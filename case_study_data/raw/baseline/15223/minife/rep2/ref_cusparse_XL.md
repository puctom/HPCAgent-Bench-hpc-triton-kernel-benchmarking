# minife ref_cusparse @ XL (float64)

2026-12-14T09:10:06 - NVIDIA GeForce RTX 5060 Ti on studgpu-node01.inf.ethz.ch - commit 9472bb9fa (+uncommitted)
Problem: {'rows': 7189057, 'nnz': 192100033, 'ptr_bytes': 4, 'idx_bytes': 4, 'val_bytes': 8}

**Timed calls (CUDA events, 10):** median 838.02 ms (all: 838.99, 837.90, 837.92, 838.00, 838.23, 838.04, 837.86, 837.85, 839.89, 838.34)

**Profiled call:** wall 844.11 ms, GPU busy 831.21 ms (98.5%), idle/host 12.90 ms; 1023 kernel launches, 414 host syncs/readbacks

| Category | ms | % of GPU busy | ops | Eff. GB/s (min bytes per op) |
|---|---:|---:|---:|---:|
| SpMV | 616.94 | 74.2 | 103 | 408.9 (91% of 448) |
| vector update | 166.54 | 20.0 | - | - |
| dot | 45.62 | 5.5 | 202 | 509.3 (114% of 448) |
| other | 1.99 | 0.2 | - | - |
| readback (DtoH) | 0.11 | 0.0 | - | - |

**Host side of the profiled call (cProfile):**

| Host activity | ms | % of wall |
|---|---:|---:|
| waiting for the GPU | 0.87 | 0.1 |
| Triton kernel launch | 0.00 | 0.0 |
| torch ops (alloc / copy) | 0.02 | 0.0 |
| Python + profiler | 843.23 | 99.9 |

| Function in the version module | Calls | Inclusive ms |
|---|---:|---:|

| Kernel (name, grid) | Category | Launches | Total ms | Mean us |
|---|---|---:|---:|---:|
| `void cusparse::csrmv_v3_kernel<std::integral_constant<bool, false>, int, int, double, doub` | SpMV | 103 | 610.48 | 5927.0 |
| `void axpy_kernel_val<double, double>(cublasAxpyParamsVal<double, double, double>) grid=[18` | vector update | 303 | 126.70 | 418.2 |
| `void dot_kernel<double, 128, 0, cublasDotParams<cublasGemvTensor<double const>, cublasGemv` | dot | 202 | 37.99 | 188.1 |
| `void scal_kernel_val<double, double>(cublasScalParamsVal<double, double>) grid=[18722, 1, ` | vector update | 99 | 26.67 | 269.4 |
| `Memset (Device)` | vector update | 103 | 12.02 | 116.7 |
| `void cusparse::(anonymous namespace)::csr_partition_kernel<int, int>(int const*, int, int,` | SpMV | 103 | 6.46 | 62.8 |
| `cupy_copy__int64_int32 grid=[1500782, 1, 1]` | dot | 1 | 5.77 | 5767.5 |
| `cupyx_scipy_sparse_has_canonical_format grid=[56165, 1, 1]` | other | 1 | 1.96 | 1958.7 |
| `Memcpy DtoD (Device -> Device)` | vector update | 4 | 1.15 | 288.0 |
| `cupy_copy__float64_float64 grid=[56165, 1, 1]` | dot | 4 | 1.12 | 279.9 |
| `void reduce_1Block_kernel<double, 128, 7, cublasGemvTensorStridedBatched<double>, cublasGe` | dot | 202 | 0.53 | 2.6 |
| `cupy_copy__int64_int32 grid=[56165, 1, 1]` | dot | 1 | 0.22 | 217.8 |
| `Memcpy DtoH (Device -> Pageable)` | readback (DtoH) | 204 | 0.11 | 0.5 |
| `cupy_cub_all_pass1 grid=[3511, 1, 1]` | other | 1 | 0.03 | 31.0 |
| `cupy_copy__int32_int32 grid=[1, 1, 1]` | dot | 2 | 0.00 | 1.9 |
| `cupy_cub_all_pass2 grid=[1, 1, 1]` | other | 1 | 0.00 | 1.8 |

**SpMV alone (cuSPARSE):** 6.123 ms per SpMV, 400 GB/s (89% of 448)

**Result check:** max |x_ref - x_v4| / max |x_v4| = 1.59e-15
