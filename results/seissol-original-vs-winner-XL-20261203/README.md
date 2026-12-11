# Original and optimized Triton measured at XL

The four-row stiffness and contiguous sparse-flux implementation was **6.63× and 7.51× faster** than the original dense Triton port in two reversed-order XL rounds. The ratio of the two implementations’ medians across rounds is **7.04×**, or **85.8% less time**. Both used the same physical RTX 5060 Ti, FP32, 442,500 cells, 84 basis functions, nine quantities, the official order-7 coefficients, and seed 0.

| Round | Original GPU median [95% CI] | Optimized GPU median [95% CI] | Speedup |
|---|---:|---:|---:|
| Original first | 233.564 [233.551, 233.576] ms | 35.246 [35.087, 35.315] ms | 6.63× |
| Optimized first | 233.726 [233.718, 233.755] ms | 31.120 [31.078, 31.245] ms | 7.51× |

The optimized runtime varied by 4.13 ms between rounds, consistent with the spread seen in the prior follow-up. Its cause remains unresolved. Intervals cover the median within each 20-call round using 9,999 percentile bootstrap resamples and seed 0. [GPU and host intervals and variances](whole-summary.csv) · [Raw samples](samples.csv)

## Measurement and validation

The CLI times ordinary whole updates on resident GPU data. The timed entry point includes scratch allocation, coefficient packing where applicable, and dispatch. Setup records the initial upload, first call including JIT or cache loading, and the first bound call separately. Timed inputs are refreshed outside the timing bracket. Each run retains 20 calls after one explicit warmup. The original is the byte-identical dense kernel used in the [original L comparison](../seissol-five-way-L-20261202/README.md). The optimized source is the previously confirmed 2,560-cell blocked configuration with four-row sharing and a 128-entry, two-warp stiffness tile. Its sparse flux packs live coefficients per update. [Source checksums](sources.sha256) · [Original source](sources/original.py) · [Optimized source](sources/winner.py)

Both implementations passed 34 NumPy checks, including the full XL case and smaller FP64, strided, changed-pattern and repeated-update cases. During the NumPy probe the original reached 6.24 GiB of peak allocated GPU memory, compared with 2.52 GiB for the optimized kernel. All four CLI runs passed compiled-reference validation and recorded 80 paired host and device samples. [Timing database](canon.db) · [Ledger](ledger.db) · [Validation status](status.csv)

Slurm job 7747 finished all measurements in 6 min 27 s. Its final summary command returned exit code 2 because it received no run label. The four saved runs were verified with explicit `--canon-run` values and the reports were recovered on the login node. The job script now passes the labels. [Slurm accounting](slurm-accounting.txt)

## Reproduction and official plots

The source tree is pinned by [revision.txt](revision.txt) with the two ordinary-call framework adapters from the [prior experiment](../seissol-triton-followup-20261203/protocol.md). From the repository root, stage this experiment in a fresh directory, then submit and render:

```bash
sbatch --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 --mem=24G \
    --time=00:26:00 --job-name=seissol-original-xl --output="$out/slurm-%j.log" "$out/run.sh" "$out"
# After completion
bash "$out/report.sh"
```

The run script calls `hpcagent-bench run-framework`; the reporting script calls `hpcagent-bench plot kernel-speedups` and `hpcagent-bench compare`. For plotting, it copies the measured canon database and gives the two Triton variants separate series names. Each stock plot selects one matched round. [Round 1 plot](speedup-r1.pdf) · [Round 2 plot](speedup-r2.pdf) · [CLI comparison table](comparison-kernels.csv)
