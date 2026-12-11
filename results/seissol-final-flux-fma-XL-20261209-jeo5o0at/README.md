# Flux FMA on the combined SeisSol stack at XL

**Flux FMA produced no repeatable whole-update speedup.** The first arm was faster in both rounds. The mean of the two round medians was 32.541 ms for the control and 32.676 ms for flux FMA. Keep the December 7 stack as the endpoint of the cumulative ablation.

| Round, timed order | Stiffness FMA only, ms [95% CI] | FMA in stiffness and flux, ms [95% CI] | Flux FMA change |
| --- | ---: | ---: | ---: |
| 1, control first | 32.057 [31.989, 32.155] | 33.181 [33.032, 33.340] | 3.51% slower |
| 2, flux FMA first | 33.025 [32.965, 33.219] | 32.171 [32.080, 32.261] | 2.59% faster |

The intervals quantify within-round variability. The reversal across rounds limits attribution to the FMA setting. The table uses conventional medians of the retained GPU-event timings. The CLI progress log prints the upper middle host timing.

## Validation and instruction evidence

Both variants passed 34 NumPy checks, including full XL FP32, smaller FP64 cases, and stride, sparsity and tail cases. The CLI compiled-reference checks passed before and after timing in all four runs. Static disassembly confirms that the 48 FMUL instructions and corresponding adds in contiguous FP32 flux were replaced by 48 FFMA instructions in both the full and tail chunks. Two FADD instructions remain in the FMA-enabled binary. These are static counts in the binary. [Instruction counts](assembly/instructions.tsv) · [Control SASS](assembly/control-full.sass) · [Flux FMA SASS](assembly/fluxfma-full.sass) · [Validation status](status.csv)

## Protocol and artifacts

Slurm job 10574 used one RTX 5060 Ti with 16,311 MiB of reported memory on studgpu-node01 and completed in 7 min 44 s. The workload was the official FP32 XL order-7 preset with 442,500 cells, 84 basis entries, nine quantities and input seed 0. The two archived sources differ by one flux launch flag. Each ordinary update includes allocation, packing and dispatch on GPU-resident inputs. Upload, input refresh, and first-call JIT or cache loading are logged outside steady state. Every run retained 20 host/device sample pairs after one warmup. Intervals are 95% percentile bootstrap intervals with 9,999 resamples and seed 0. [Raw timings](samples.csv) · [Timings and sample variance](whole-summary.csv) · [Slurm accounting](slurm-accounting.txt) · [Environment and progress](slurm-10574.log) · [Source hashes](sources.sha256) · [Revision](revision.txt) · [Runner](run.sh) · [Ledger](ledger.db)
