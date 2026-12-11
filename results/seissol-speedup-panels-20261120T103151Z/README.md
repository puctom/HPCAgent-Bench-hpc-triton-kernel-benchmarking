# Revised SeisSol speedup panels

[Original-input runtime plot](runtimes_original_pattern.png) / [PDF](runtimes_original_pattern.pdf): one panel showing NumPy, Numba, naive Triton and optimized Triton at S/M/L. Only original coefficient inputs and call-time measurements are included; the fully dense panel is omitted. Blue/green/pink palette. Reproduce from the saved CSV with `python plot.py --runtime-only`; no benchmarks are rerun. The twelve plotted rows are saved in `runtimes_original_pattern.csv`.

The current palette uses blue for naive Triton and pink for optimized Triton. Previous figures and the original plotting script are preserved in `previous-colors/`. All numeric CSVs are unchanged by this style update.

Replotted existing measurements without rerunning any benchmarks. Each figure has a NumPy-baseline panel and a Numba-baseline panel; each shows only naive and optimized Triton at S/M/L. CPU runtimes serve as denominators and are not plotted as bars.

[Original coefficients](speedups_original_pattern.png) / [PDF](speedups_original_pattern.pdf) · [Fully dense coefficients](speedups_fully_dense.png) / [PDF](speedups_fully_dense.pdf)

[Original coefficients including setup](speedups_original_pattern_with_setup.png) / [PDF](speedups_original_pattern_with_setup.pdf) · [Fully dense including setup](speedups_fully_dense_with_setup.png) / [PDF](speedups_fully_dense_with_setup.pdf)

Ratios use median whole-call host-clock times from 40 samples per original case. Call-only versions exclude input setup/transfers; setup versions include them. Both exclude output download and compilation. GPU RTX5060Ti; CPU Xeon E5-2680v4,3threads; float64. S/M/L batches1024/32768/181525.

Source measurements and numeric comparisons are recorded in provenance.json. All48speedup ratios match the previous result exactly. The original plots and timing files are preserved.
