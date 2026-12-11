# What transferred from SeisSol at XL

The **128-entry, two-warp tile transferred to row reduction** and reduced its GPU time by 2.3–3.5%. Reusing sparse flux in batched SeisSol GEMM increased time by 2.5–2.9%. Enabling FMA in the portfolio matvec changed the generated instructions, with a sub-percent result that did not reproduce in reverse order.

| Direct transfer | Original → candidate, first round | Original → candidate, reverse round | Speedup and 95% CI by round |
| --- | ---: | ---: | --- |
| Sparse flux → batched SeisSol GEMM | 10.714 → 10.976 ms | 10.704 → 11.011 ms | 0.976 [0.972, 0.980] · 0.972 [0.967, 0.976] |
| 128-entry, two-warp tile → row reduction | 5.452 → 5.262 ms | 5.446 → 5.319 ms | 1.036 [1.029, 1.046] · 1.024 [1.011, 1.032] |
| FMA → portfolio matvec | 5.367 → 5.325 ms | 5.394 → 5.395 ms | 1.008 [1.000, 1.014] · 1.000 [0.992, 1.007] |

These are whole-call GPU-event medians. Each candidate uses the unchanged original Triton port as its control. Slurm job 11538 used one RTX 5060 Ti and finished in 8 min 54 s. It passed all 12 S NumPy comparisons, spanning FP32 and FP64, and all 12 FP32 XL CLI runs passed compiled-reference validation before and after timing. Each arm retained 20 samples per round after one warmup. [Protocol](protocol.md) · [Raw host and device samples](samples.csv) · [Medians, variance and intervals](matched.csv) · [Validation status](status.csv) · [Slurm accounting](slurm-accounting.txt)

The batched GEMM result includes packing on every call. The standalone update still streams I and reads and writes Q. This comparison measures the net cost of the pack and changed traversal. Stage-level contributions remain unmeasured. In portfolio optimization the XL matvec PTX changed from separate multiply/add instructions to fused multiply-add. The whole-call result illustrates the small impact of this particular instruction change. [Original matvec PTX](assembly/portfolio-original-XL.ptx) · [Fused matvec PTX](assembly/portfolio-fma-XL.ptx)
