# Handover: `jan/case-study-plots` (roofline plots)

**Branch:** `origin/jan/case-study-plots`, built on Yagiz's `case-study-data` with his latest commits merged in
(miniFE v11/v12 and the warm-cache profile). Nothing in his data or tools is changed. All scripts only read
`case_study_data/case_study.db` and the profile exports in `case_study_data/raw/profile/<job>/`.

## What's there

- `case_study_data/plots/make_plots.py` makes two figures per kernel in `case_study_data/figures/`:
  `<kernel>_runtime` and `<kernel>_roofline`. Each comes as `.pdf`, `.png`, an `.md` table and the `.csv` input.
  Run it from the repo root on a login node: `python case_study_data/plots/make_plots.py`.
- `team_plots/roofline.py` has one fix to the team template: the x range always includes the ridge. Otherwise the
  DRAM roof label lands off the roof (CLOUDSC, SpTRSV).
- `case_study_data/plots/version_names.py` has the short names for the `vN` versions used on every axis. Edit them
  there.
- `case_study_data/plots/traffic_bounds.py` and `TRAFFIC.md` put DRAM traffic bounds next to the measured traffic
  (see below). Run it with `python case_study_data/plots/traffic_bounds.py`.
- `case_study_data/plots/README.md` explains how the figures are computed.

## How a roofline point is computed

- **x:** executed flops ÷ DRAM read + write bytes, both for one call.
  - Flops are adds + muls + 2 × FMAs in the kernel's precision, over all kernels of the call. They come from the
    kernel-by-kernel Nsight Compute profile (jobs 15222 and 15479).
  - Bytes come from the whole call profiled as one range with warm caches (`dram_*_bytes_call`, jobs 15463 and
    15480). L2 reuse between kernels, late write-backs and device copies are counted as in the real run.
  - The kernel-by-kernel byte counts are not used: Nsight empties the L2 before every kernel there, which had put
    some vloc points above the DRAM roof.
- **y:** the same flops ÷ the median call time from the timing jobs (3 jobs × 10 calls).
- **Roofs:** 448 GB/s, and 370 Gflop/s for fp64 or the fp32 peak for fp32 kernels. No point is above the roof; the
  highest are at 92%.
- **Labels:** most are placed automatically. The ones that collided got manual offsets in `LABELS` in
  `make_plots.py` (miniFE including v11/v12, vloc, SeisSol). If points move, check those first.
- **lavaMD** uses decade-only x ticks, because its range is so wide that the normal ticks run into each other.

## Traffic bounds (`TRAFFIC.md`, table in `figures/traffic_bounds.csv`)

- **Unconditional lower bound per kernel:** what any implementation must move. Every needed input is read once and
  every output written once, minus one L2 at each end. No measured version is below it; SeisSol `fused` is the
  closest, at 1.03×.
- **Conditional bound, miniFE only:** assumes the matrix is stored explicitly in fp64 (upper half, int32 indices)
  and read by every SpMV. That's 128.9 GB per call. v12 measures 208.5 GB (1.62×).
- **Traffic model per version:** each launch reads and writes each of its arrays once, with no L2 reuse. Compared
  with the measurement:
  - miniFE matches within 1%;
  - vloc and SeisSol are below it, because they reuse data through the L2;
  - lavaMD and CLOUDSC are above it, because their kernels read the same data several times.
- **Launch check:** the script also checks each version's kernel launches against its profile export; all match.

## If the data changes

After Yagiz rebuilds `case_study.db`, rerun both scripts. New versions are picked up automatically, but a new `vN`
needs:

- a short name in `version_names.py`;
- for `traffic_bounds.py`, its launches in that kernel's traffic model, or the launch check reports a mismatch.

## Open: a theory roofline

Plot x = useful flops (the `work` table) ÷ the lower bound. Then no point can sit above the roof, and the height
shows how far each version is from the best possible. For miniFE, show the conditional bound next to the
unconditional one. This isn't drawn yet.
