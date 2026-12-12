# minife v5 SpMV: rows per program on 4 warps (XL, int32 indices, NVIDIA GeForce RTX 5060 Ti)

Median of 30 CUDA-event-timed launches; GB/s = 2.48 GB min bytes per SpMV / time.

| Rows per program | Rows per thread | ms per SpMV | GB/s | % of 448 GB/s | Same result as 4 rows |
|---:|---:|---:|---:|---:|:-:|
| 4 | 1 | 8.277 | 299 | 67% | yes |
| 8 | 2 | 8.061 | 307 | 69% | yes |
| 16 | 4 | 8.044 | 308 | 69% | yes |
| 32 | 8 | 8.072 | 307 | 69% | yes |
