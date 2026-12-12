# QE kernels in Triton: materials, 11 Dec 2026

- **Slides:** [PDF](qe_spectral_slides.pdf), [PPTX](qe_spectral_slides.pptx), exported from [Google Slides](https://docs.google.com/presentation/d/1tr0BN8Sa_V8EkPVIKni_u_tTD37q3poIxiIeoyNm1kI/edit)
- **Artifact:** [GPU Kernels Field Guide](https://claude.ai/artifact/5uVWdtro6cwDYhcBcCCJ4J), an interactive explainer: GPU basics, the vloc versions, and why each optimization works, with measurements
- **Code and results:** [`qe_vloc_psi_k_acc/triton_variants`](../../hpcagent_bench/benchmarks/scientific_computing/spectral_methods/qe_vloc_psi_k_acc/triton_variants/README.md)

## Scope

The vloc optimizations (batching bands, folding the FFT scale into the multiply, L2-sized chunks)
were mostly devised in isolation, on this one kernel. They could apply to other kernels too;
beyond first tries on `vexx_k` and `cegterg`, that hasn't been explored much yet.

## Known issue

Slide 9 and the L2 takeaway on slide 16 say chunking saves only DRAM writes. That came from a profiler
setting that flushes the cache before each kernel. With a warm cache, reads drop too (L, fp64:
3.83 → 1.39 GB). The vloc README has the corrected numbers.
