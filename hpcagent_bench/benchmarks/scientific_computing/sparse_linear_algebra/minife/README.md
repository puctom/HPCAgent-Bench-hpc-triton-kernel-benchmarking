# minife: Triton versions

The harness only loads `minife_triton.py`, which re-exports `minife()` from one version file. `GRADED` in that file
picks the version (currently `v8`). To run another one without editing anything, set
`MINIFE_TRITON_VERSION=v5` (for example).

Almost all of the time goes into CG: one SpMV, two dot products and three vector updates per iteration, on a 27-point
stencil matrix (at most 27 nonzeros per row). The two `.item()` reads per iteration stay, because the reference's
stopping tests run on the host.

## Versions

Times are harness medians at preset XL (fp64, RTX 5060 Ti, 2026-12-02). Every version passed validation.

| Version | Change | XL (ms) | vs base | vs v0 | vs Numba |
|---|---|---:|---:|---:|---:|
| v0 | Baseline: one program per SpMV row looping over its nonzeros, one-program dot, one element per thread | 15054 | | 1.0x | 0.31x |
| v1a | SpMV row spread over a warp: one nonzero per thread, `tl.sum` per row | 2524 | 5.97x (v0) | 6.0x | 1.86x |
| v1b | 4 rows per SpMV program (4 warps), for occupancy | 2237 | 1.13x (v1a) | 6.7x | 2.10x |
| v2a | Parallel dot: partial sums from n/1024 programs, then one program adds them | 1198 | 1.87x (v1b) | 12.6x | 3.92x |
| v2b | Dot with 8 elements per thread and unmasked full blocks (16-byte loads) | 1123 | 1.07x (v2a) | 13.4x | 4.19x |
| v3 | Same for the vector updates | 1121 | 1.00x (v2b) | 13.4x | 4.19x |
| v4 | int32 column indices, cast once per call (12 instead of 16 bytes per nonzero) | 1040 | 1.08x (v3) | 14.5x | 4.52x |
| v5 | 32 rows per SpMV program on 4 warps: more loads in flight per thread | 1016 | 1.02x (v4) | 14.8x | 4.63x |
| v6 | Fusion: p.Ap inside the SpMV; x and r updates and r.r in one kernel | 1199 | 0.85x (v5) | 12.6x | 3.92x |
| v7 | 8 lanes per row, each summing 4 nonzeros (shorter row reduction) | 793 | 1.28x (v5) | 19.0x | 5.93x |
| **v8** | **v7 plus v6's fusion** | **765** | 1.04x (v7) | 19.7x | 6.15x |

Numba (CPU) baseline: 4701.8 ms.

Measured more carefully (5 warm-up calls, then 30 calls timed with CUDA events, 3 separate processes), v8 takes
753.9 ms. That is 1.10x faster than the same CG written with cuSPARSE SpMV and cuBLAS dots (829.6 ms), and it reaches
about 90% of the DRAM bandwidth limit (448 GB/s) for the traffic CG cannot avoid.

## Notes

- **v6 was slower and v8 is not, with the same fusion.** v5's SpMV was limited by instruction issue. Adding the dot
  to it cost more than the saved pass over p and Ap, and register use went up (48 per thread), which lowered
  occupancy. v7's SpMV is limited by memory and has spare issue slots, so in v8 the fused dot costs nothing.
- **Why v7 helps.** With 32 lanes per row and only 27 nonzeros, 5 of 32 lanes idle and the reduction takes 5 steps.
  8 lanes x 4 nonzeros wastes the same 5 slots but needs only 3 reduction steps, and each thread does more useful
  loads.
- **Tried and dropped.** A flat "CSR-stream" SpMV (the nonzeros of 37 rows packed back to back in one 1024-wide
  vector, then a prefix sum to split them per row) took 1486 ms: the scan cost more than the padding it saved.

## Triton limitations hit

- No grid-wide sync. Every reduction ends in per-program partial sums and needs a second launch to add them, and the
  `p = r + beta p` update cannot be fused into the SpMV, because the SpMV reads p from rows other programs update.
- Masked-out lanes still execute their instructions. Tiles are powers of two, so with 27 nonzeros per row part of
  every tile is padding.
- The thread layout of a tile is chosen by the compiler. Getting a particular rows x lanes mapping means writing the
  loop so that the compiler picks it (v7's `tl.static_range` loop over a 32 x 8 tile).
