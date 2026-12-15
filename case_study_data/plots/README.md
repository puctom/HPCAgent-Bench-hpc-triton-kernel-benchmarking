# Case-study plots

Figures and tables built from `case_study_data/case_study.db` (and, for the traffic bounds, the Nsight Compute
exports in `raw/profile/<job>/`). The scripts only read the data; they never change the database or `tools/`.
Run them from the repository root on a login node (no GPU needed).
The state of the branch and what is open: `HANDOVER.md`.

| Script | Writes |
|---|---|
| `make_plots.py [--out DIR]` | per kernel `<kernel>_runtime` and `<kernel>_roofline` (`.pdf`, `.png`, `.md` table, `.csv` input) in `case_study_data/figures/` |
| `traffic_bounds.py` | `figures/traffic_bounds.csv` and the table in `TRAFFIC.md` |
| `sptrsv_level_stats.py` | `sptrsv_level_stats.json`, per-level sums of the SpTRSV XL input that `traffic_bounds.py` needs (~1 min, CPU) |
| `version_names.py` | nothing: the short display names of the versions labelled only `vN`; edit them there |

## Runtime figures

- One bar per version in story order, then the reference implementations: the external CUDA codes run through the
  harness (lavaMD's Rodinia port; HeCBench is left out as it is the same code) and the baselines measured outside it
  (Numba on 48 CPU cores, cuSPARSE).
- Time: median of all 30 timed calls (3 timing jobs x 10 calls). The whisker is the envelope of the three per-job 95%
  confidence intervals of the median, so it covers the job-to-job spread as well. cuSPARSE: 3 repeats x 10 calls, the
  same way. Numba: repeat 1 (`cpu-numba`) only.
- Each bar is split into a few groups of GPU kernels plus host / launch gaps. The shares come from the Nsight Compute
  capture of one call; host share = 1 - profiled GPU time / median call time (at least 0). References without a
  profile are one solid bar.
- The label on each bar: time and speedup over the kernel's plain port. A bar more than 3x the next longest is cut and
  marked.

## Roofline figures

Measured points only: executed flops (fp64 or fp32 adds + muls + 2 x FMAs, thread level, all kernels of one call) and
DRAM bytes (read + write), over the median call time. Flops come from the kernel-by-kernel profile (jobs 15222,
15479); bytes from the whole call profiled as one range with warm caches (`dram_*_bytes_call`, jobs 15463, 15480), so
L2 reuse between kernels, late write-backs and device copies count as in the real run. The kernel-by-kernel bytes
are not used: Nsight flushes the L2 before every kernel there, which put some vloc points above the DRAM roof.
`TRAFFIC.md` compares the measured bytes with lower bounds and a per-version model.
