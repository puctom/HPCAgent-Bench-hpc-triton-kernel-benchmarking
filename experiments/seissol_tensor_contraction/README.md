# SeisSol tensor-contraction handover

Start with the [case study](CASE_STUDY.md) for the contraction, the optimization sequence, and the hardware evidence. The [one-page illustrated summary](../../results/seissol-tensor-comparison-XL-20261209-bab51d01/seissol-case-study.pdf), [10 December meeting materials](meeting-2026-12-10/README.md), and [follow-up hardware summary](../../results/seissol-layout-stalls-XL-20261210-AusvaQrO/hardware-summary.pdf) cover the report and presentation.

## Final Triton implementation

The benchmark loads [seissol_tensor_contraction_triton.py](../../hpcagent_bench/benchmarks/scientific_computing/dense_linear_algebra/seissol_tensor_contraction/seissol_tensor_contraction_triton.py) through its ordinary `kernel(Q, I, kDivM, star)` entry point. It updates `Q` in place. This file is byte-for-byte the [measured column-run variant](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/sources/columnruns.py). The [original team port](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/sources/original.py) and all intermediate steps are in the same archive.

The combined implementation packs live coefficients from the current inputs, enables scalar FMA in stiffness, processes 2,560 cells per chunk, shares field loads across four stiffness rows, and unrolls consecutive runs of four live columns. It uses a 16-cell tiled intermediate and a sparse flux pass with FMA disabled. The 16-cell layout reduced stiffness store sectors in the follow-up profile, with mixed whole-call results. Enabling flux FMA had no repeatable whole-call benefit. The tensor-core and fused variants remain available with their matched controls. [Cumulative ablation](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/README.md) · [Layout profile](../../results/seissol-layout-stalls-XL-20261210-AusvaQrO/README.md) · [Flux FMA](../../results/seissol-final-flux-fma-XL-20261209-jeo5o0at/README.md)

At FP32 XL, one RTX 5060 Ti processed 442,500 cells with 84 basis functions and nine quantities per cell. The mean of the two round medians fell from **238.59 ms to 33.03 ms (7.22×)**. The two matched rounds gave **7.33×** and **7.12×**. Each retained 20 host/device sample pairs per arm after one warmup. The archived run used seed 0 and GPU-resident inputs. Allocation, coefficient packing, and dispatch were inside the ordinary-call measurement. The archive includes sample variance and 95% bootstrap intervals. [Raw timings](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/samples.csv) · [Summary statistics](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/whole-summary.csv) · [Protocol](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/protocol.md)

## Run data and supporting files

Each archive keeps the available per-call samples or timing ledger, sources, validation output, environment and scheduler logs, and profiling evidence. Reads of the SQLite ledgers and canon databases should use a read-only connection. Use each run’s source and recorded dimensions when comparing it with later experiments.

| Evidence | Archive |
| --- | --- |
| Eight-step XL ablation and exact source selection | [Protocol, samples, sources, and plots](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/) |
| December 7 combined stack, original/winner comparison, and XL finalists | [Combined stack](../../results/seissol-combined-stack-XL-20261207/) · [Original vs. winner](../../results/seissol-original-vs-winner-XL-20261203/) · [XL winners](../../results/seissol-winners-XL-20261203/) |
| XL tensor cores, register/warp fusion, and flux FMA | [Tensor comparison](../../results/seissol-tensor-comparison-XL-20261209-bab51d01/) · [Warp fusion](../../results/seissol-warp-fusion-XL-20261209-vlWvNuke/) · [Flux FMA](../../results/seissol-final-flux-fma-XL-20261209-jeo5o0at/) |
| XL executed-FLOP roofline, stalls, and scratch-layout test | [Nsight captures, exported counters, and report](../../results/seissol-layout-stalls-XL-20261210-AusvaQrO/) |
| M/L stiffness precision and instruction evidence | [M probe](../../results/seissol-stiffness-probe-20261202-b/) · [L stiffness ablation](../../results/seissol-stiffness-ablation-L-20261207/) |
| Mapping, packing, graphs, and portability experiments | [L mapping](../../results/seissol-triton-mapping-L-20261203/) · [Index and input order](../../results/seissol-triton-index-input-order-L-20261207/) · [Graph profile](../../results/seissol-graph-profile-L-20261203/) · [XL transfer to other ports](../../results/seissol-optimization-transfer-XL-20261209-aBplj4sZ/) |
| Earlier SeisSol measurements and utilities | [FP64 sparse study](../../results/seissol-sparse-20261118T141209Z-4446/) · [November comparison](../../results/seissol-comparison-20261120T082248Z-4665/) · [Timeline profile](../../results/seissol-profile-20261120T075218Z/) · [Experiment scripts](.) |
| Original ports across the dense portfolio | [Historical ten-port GPU archive](../../results/dense-naive-20261120T095155Z/) · [Matched XL GPU archive](../../results/dense-port-comparison-XL-20261209-Lk2oWVJE/) · [Euler Numba archive](../../dense-numba-results/) · [Meeting values and intervals](meeting-2026-12-10/dense-ports-values.csv) |

The remaining SeisSol campaigns are alongside these directories under [results](../../results/). The portfolio’s Numba comparison uses archived **48-core** Euler runs. The SeisSol batched GEMM pilot used a different CPU model from the other eight runs. Keep those data separate from any eight-core SeisSol CPU baseline. The November SeisSol experiments used different batch sizes, mostly FP64, and a three-thread CPU setup. [Euler comparability notes](../../dense-numba-results/comparability.json)

## Reproduce the analysis or run validation

For the meeting figures, run from a disposable copy of this checkout with the repository environment active. The generator writes to its own directory.

```bash
MPLBACKEND=Agg python experiments/seissol_tensor_contraction/meeting-2026-12-10/build.py \
  results/dense-port-comparison-XL-20261209-Lk2oWVJE
```

For a historical run, use its `revision.txt`, source checksums, and runner where available. Re-create the isolated `tree/` from the pinned Git revision, or the corresponding CPU source tarball for the dense portfolio. Overlay the archived files inside that run’s `tree/`, which include its framework adapter where used. Use a fresh output directory and a Slurm allocation. The runners copy variants into that isolated tree and write logs and databases to the supplied output directory. [Cumulative run protocol](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/protocol.md) · [Tensor run protocol](../../results/seissol-tensor-comparison-XL-20261209-bab51d01/protocol.md) · [Historical launch notes](LAUNCH.md)

The exact selected source passed 34 archived NumPy checks covering full FP32 XL, smaller FP64, irregular and dense coefficients, strided tensors, a chunk tail, changed coefficients, and repeated in-place updates. It also passed the two archived XL compiled-reference CLI runs. Plain TF32 failed the accuracy gate in the stiffness probe. The measured compensated TF32 and register-fused variants passed their checks and ran slower than their respective scalar controls. [Selected-source NumPy results](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/columnruns-XL-checks.json) · [Compiled-reference statuses](../../results/seissol-cumulative-ablation-XL-20261209-0ahjokft/status.csv) · [Plain TF32 results](../../results/seissol-stiffness-probe-20261202-b/tf32-checks.json)

For a fresh run of the installed kernel, start with the repository CLI on a scheduled GPU. Switch to XL only after the S check passes and the allocation can fit the XL workload. Set a fresh output path, `HPCAGENT_BENCH_SEEDS_INPUT_DIST=0`, and `HPCAGENT_BENCH_MEASUREMENT_WARMUP=1` for a matched timing campaign.

```bash
hpcagent-bench run-framework -b seissol_tensor_contraction -f triton -p S \
  -d float32 -r 20 --validate --no-ignore-errors \
  --canon-db "$out/canon.db" --ledger-db "$out/ledger.db" --canon-run seissol-S
```

The handover was assembled on the v1.0.6 integration. Local checks passed for 109 repository tests and 20 Triton interpreter updates against NumPy. All four Triton stages compiled offline for the RTX 5060 Ti target in FP32 and FP64 with contiguous and strided inputs. The native-emission test reproduced the base commit’s C/C++ `blasint` compile failure on this host. Performance and GPU validation come from the saved runs.

The artifacts preserve the original paths, including deliberately archived ignored CSVs, logs, and SQLite files. Compiler caches, duplicated work trees, virtual environments, SQLite sidecars, and unrelated workspace state stay local.
