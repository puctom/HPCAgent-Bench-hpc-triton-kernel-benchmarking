# XL comparison of SeisSol stiffness mappings

One scheduled RTX 5060 Ti runs four frozen implementations from the [L stiffness study](../seissol-stiffness-ablation-L-20261207/sources/). The four arms are tiled-scratch sparse scalar, dense compensated TF32, block-sparse compensated TF32, and hybrid scalar/compensated TF32. Each uses 2,560-cell chunks, 16-cell scratch layout, and the same sparse flux kernel with fusion disabled. The scalar control has the same source hash as the tiled-scratch step in the [eight-variant XL study](../seissol-cumulative-ablation-XL-20261209-0ahjokft/sources.sha256). There is no column-run encoding in this control. [Source hashes](sources.sha256)

The official workload is order seven, 442,500 cells, FP32, input seed 0. Before timing any arm, the existing NumPy probe compares all four against the reference, including a full XL FP32 update, smaller FP64 updates, strides, changed masks and repeated updates. The repository CLI validates against the compiled reference and retains all 20 host/device timing pairs per arm per round after one explicit warmup. Round one proceeds in the order above and round two reverses it on the same physical GPU. The ordinary-call adapter binds resident tensors at fixed addresses and refreshes inputs outside timing. Allocations, coefficient preparation, kernel dispatch and the update are timed. Upload, the first call including compilation/cache loading, and refresh costs have their own setup logs. [Runner](run.sh) · [Environment](env.sh) · [Ordinary call binding](fixed_plan.py) · [Probe](probe.py)

Device medians and sample variances come from the ledger. Per-round median and ratio intervals use 9,999 percentile bootstrap resamples, seed 0 and all 20 observations. Each ratio independently resamples the two implementations within a round. Both rounds share an allocation. Intervals describe sampling variation within that round and do not capture day-to-day or card-to-card variation. Use comparisons within matched experiments. The L profiles and the two XL experiments have different allocation IDs. [Median and variance export](summarize.py) · [Device runtime ratios](compare_timings.py)

## Reproduction

From the repository root, create a fresh result directory, copy this directory's runner, environment, validation and summarization scripts, sources and checksum manifest, then stage the pinned tree in its `tree/` subdirectory. The revision is recorded in [revision.txt](revision.txt). The two archived framework adapter files are `tree/hpcagent_bench/frameworks/triton_framework.py` and `tree/hpcagent_bench/frameworks/seissol_fixed_plan.py`. The isolated tree here was copied from the archived cumulative XL experiment with per-variant fresh compiler caches. Set `out` to the absolute path of the fresh directory. Submit from the root with the existing virtual environment.

```bash
sbatch --parsable --no-requeue --account=dphpc --partition=jobs --gpus=5060ti:1 \
  --cpus-per-task=3 --mem=24G --time=00:38:00 --job-name=seissol-tensor-XL \
  --output="$out/slurm-%j.log" "$out/run.sh" "$out"
```

After completion, reproduce the timing ratios and figures on CPU. The figures also read the named sibling archives for the cumulative XL ablation and the L profile.

```bash
PYTHONPATH="$out/tree" .venv/bin/python "$out/compare_timings.py"
PYTHONPATH="$out/tree" .venv/bin/python "$out/figures.py"
```

The machine-code provenance compares the ELF `.text._stiffness` (column runs) or `.text._tensor_stiffness` (three tensor implementations) section of the cubin in each listed Triton cache directory. Full-chunk instruction bytes match between the L archive and corresponding XL experiment. The L dynamic instruction counts come from Nsight Compute. [Section hashes](instruction-provenance.tsv) · [L profile and disassembly](../seissol-stiffness-ablation-L-20261207/README.md)

