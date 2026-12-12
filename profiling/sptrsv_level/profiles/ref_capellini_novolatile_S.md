# sptrsv_level capellini_novolatile reference @ S (float64)

2026-12-10T21:43:39 - NVIDIA GeForce RTX 5060 Ti on studgpu-node01.inf.ethz.ch. Fresh copies of all inputs before each call; every result within rtol 1e-09, atol 1e-11 of SciPy.

| routine | median ms (20 calls) | min | max |
|---|---:|---:|---:|
| CapelliniSpTRSV mix (commit adc6cd5): preprocessing once untimed; timed: int64->int32 cast + flag reset + solve kernel [libcapellini_shim_novolatile.so] | 1.274 | 1.243 | 1.343 |
