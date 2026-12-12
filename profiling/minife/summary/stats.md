# minife at XL: medians with 95% confidence intervals

From canon.db (CLI, 1 warm-up + 20 timed calls, validated); computed by profiling/tools/stats_minife.py. Speedups with bootstrap 95% CIs are in stats.json.

| Version | Change | Median (ms) | 95% CI (ms) | vs base | vs Numba |
|---|---|---:|---:|---:|---:|
| v0 | naive (1 element per thread) | 15,528.28 | [15,501.94, 15,532.00] |  | 0.30x |
| v1a | SpMV row over the 32 threads of a warp | 2,573.22 | [2,571.34, 2,575.49] | 6.03x (v0) | 1.83x |
| v1b | 4 rows per SpMV program (4 warps) | 2,277.84 | [2,275.32, 2,281.57] | 1.13x (v1a) | 2.06x |
| v2a | parallel dot: partials + 1 final program | 1,209.27 | [1,208.83, 1,209.63] | 1.88x (v1b) | 3.89x |
| v2b | dot: 8 elements/thread, 16-byte loads | 1,129.89 | [1,129.17, 1,130.23] | 1.07x (v2a) | 4.16x |
| v3 | same for the vector updates | 1,127.10 | [1,126.33, 1,127.45] | 1.00x (v2b) | 4.17x |
| v4 | int32 column indices | 1,060.75 | [1,060.55, 1,060.92] | 1.06x (v3) | 4.43x |
| v5 | 32 rows per SpMV program | 1,039.99 | [1,039.91, 1,040.19] | 1.02x (v4) | 4.52x |
| v6 | fusion: p.Ap in SpMV, x/r update + r.r | 1,229.76 | [1,229.49, 1,229.96] | 0.85x (v5) | 3.82x |
| v7 | SpMV: 8 threads/row x 4 nonzeros (loop) | 797.15 | [795.88, 798.26] | 1.30x (v5) | 5.90x |
| v8 | v7 + the fusion of v6 | 763.79 | [763.56, 763.91] | 1.04x (v7) | 6.16x |
