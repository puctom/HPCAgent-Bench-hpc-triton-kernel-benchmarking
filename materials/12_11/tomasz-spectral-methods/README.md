# QE kernels in Triton: materials, 11 Dec 2026

- **Slides:** [PDF](qe_spectral_slides.pdf), [PPTX](qe_spectral_slides.pptx), exported from [Google Slides](https://docs.google.com/presentation/d/1tr0BN8Sa_V8EkPVIKni_u_tTD37q3poIxiIeoyNm1kI/edit)
- **Artifact:** [GPU Kernels Field Guide](https://claude.ai/artifact/5uVWdtro6cwDYhcBcCCJ4J), an interactive explainer: GPU basics, the vloc versions, and why each optimization works, with measurements
- **Code and results:** [`qe_vloc_psi_k_acc/triton_variants`](../../../hpcagent_bench/benchmarks/scientific_computing/spectral_methods/qe_vloc_psi_k_acc/triton_variants/README.md)

## Optimizations at a glance (vloc, L, fp64, RTX 5060 Ti)

What worked, cumulative:

| Step | Why it helps | Time per call |
|---|---|---|
| Baseline | one band at a time; the GPU often waits for Python | 75.8 ms |
| Batch the bands | far fewer launches, so the GPU no longer sits idle | 46.2 ms |
| Fold the FFT scale into the multiply | removes an extra full-grid pass after each FFT | 40.9 ms |
| L2-sized chunks | data stays in cache between stages; a bigger win in fp32 at XL (2.2×) | 39.1 ms |

**The floor is cuFFT.** It is now about 90% of the GPU time, so further work on our own kernels gains little.
It also explains the poor performance at some grid sizes: cuFFT is fast when the size factors into 2, 3, 5 and 7,
while a prime size (131 vs 132) costs about 7.5× more per point in fp64 (1.3× in fp32).

**Next:** Tomasz will try to see whether this can be tackled in any way.

Details and measurements: [GPU Kernels Field Guide](https://claude.ai/artifact/5uVWdtro6cwDYhcBcCCJ4J)

## Scope

The vloc optimizations (batching bands, folding the FFT scale into the multiply, L2-sized chunks)
were mostly devised in isolation, on this one kernel. They could apply to other kernels too;
beyond first tries on `vexx_k` and `cegterg`, that hasn't been explored much yet.

## Known issue

Slide 9 and the L2 takeaway on slide 16 say chunking saves only DRAM writes. That came from a profiler
setting that flushes the cache before each kernel. With a warm cache, reads drop too (L, fp64:
3.83 → 1.39 GB). The vloc README has the corrected numbers.
