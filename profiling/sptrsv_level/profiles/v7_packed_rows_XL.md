# sptrsv_level v7_packed_rows @ XL (float64)

2026-12-12T18:13:55 - NVIDIA GeForce RTX 5060 Ti on studgpu-node01.inf.ethz.ch - commit d4e290f69 (+uncommitted)
Problem: {'rows': 914898, 'nnz': 28191660, 'ptr_bytes': 8, 'idx_bytes': 8, 'val_bytes': 8, 'dot_arrays': 2.0}


**Profiled call:** wall 12.86 ms, GPU busy 8.08 ms (62.8%), idle/host 4.78 ms; 22 kernel launches, 4 host syncs/readbacks

| Category | ms | % of GPU busy | ops | Eff. GB/s (min bytes per op) |
|---|---:|---:|---:|---:|
| SpTRSV | 7.95 | 98.4 | 1 | 60.4 (13% of 448) |
| other | 0.10 | 1.3 | - | - |
| dot | 0.01 | 0.2 | 1 | 1197.5 (267% of 448) |
| vector update | 0.01 | 0.1 | - | - |
| readback (DtoH) | 0.00 | 0.0 | - | - |

**Host side of the profiled call (cProfile):**

| Host activity | ms | % of wall |
|---|---:|---:|
| waiting for the GPU | 7.89 | 61.3 |
| Triton kernel launch | 0.17 | 1.3 |
| torch ops (alloc / copy) | 0.33 | 2.6 |
| Python + profiler | 4.47 | 34.8 |

| Function in the version module | Calls | Inclusive ms |
|---|---:|---:|
| `sptrsv_level` | 1 | 4.84 |
| `sptrsv_packed_rows` | 1 | 4.69 |
| `tile_table` | 1 | 4.26 |
| `device_array` | 7 | 0.10 |
| `lanes_for` | 1 | 0.03 |

| Kernel (name, grid) | Category | Launches | Total ms | Mean us |
|---|---|---:|---:|---:|
| `sptrsv_packed_rows_kernel grid=[229608, 1, 1]` | SpTRSV | 1 | 7.95 | 7953.7 |
| `cupy_subtract__int64_int64_int64 grid=[7148, 1, 1]` | other | 1 | 0.02 | 18.6 |
| `cupy_take grid=[1794, 1, 1]` | other | 4 | 0.02 | 3.9 |
| `void cub::CUB_300102_SM_750_800_860_890_900_1000_1200::detail::scan::DeviceScanKernel<cub:` | other | 1 | 0.01 | 14.2 |
| `cupy_searchsorted_kernel grid=[1794, 1, 1]` | other | 1 | 0.01 | 13.6 |
| `cupy_floor_divide__int64_int_int64 grid=[7148, 1, 1]` | other | 1 | 0.01 | 11.8 |
| `cupy_copy__int64_int64 grid=[7148, 1, 1]` | dot | 1 | 0.01 | 9.4 |
| `cupy_add__int64_int_int64 grid=[7148, 1, 1]` | other | 1 | 0.01 | 9.3 |
| `void at::native::vectorized_elementwise_kernel<2, at::native::FillFunctor<long>, std::arra` | vector update | 1 | 0.01 | 6.8 |
| `cupy_subtract__int64_int64_int64 grid=[1794, 1, 1]` | other | 2 | 0.01 | 3.1 |
| `cupy_add__int64_int_int64 grid=[1794, 1, 1]` | other | 2 | 0.01 | 2.8 |
| `cupy_add__int64_int64_int64 grid=[1794, 1, 1]` | other | 1 | 0.00 | 3.1 |
| `cupy_minimum__int64_int64_int64 grid=[1794, 1, 1]` | other | 1 | 0.00 | 3.1 |
| `cupy_multiply__int64_int_int64 grid=[1794, 1, 1]` | dot | 1 | 0.00 | 2.8 |
| `Memset (Device)` | vector update | 1 | 0.00 | 2.2 |
| `cupy_arange__int_int_int64 grid=[1794, 1, 1]` | other | 1 | 0.00 | 2.2 |
| `void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, std::array` | vector update | 1 | 0.00 | 0.8 |
| `void cub::CUB_300102_SM_750_800_860_890_900_1000_1200::detail::scan::DeviceScanInitKernel<` | other | 1 | 0.00 | 0.7 |
| `Memcpy DtoH (Device -> Pageable)` | readback (DtoH) | 1 | 0.00 | 0.7 |
