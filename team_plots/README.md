# team_plots: one plot style for the whole team

Use these scripts (or at least `style.py`) for every figure of the report. Then all figures share fonts, sizes and
colours, and the same thing always has the same colour (Triton blue, Numba orange, ...). The rules follow the course
report template (Pueschel) and Hoefler & Belli, "Scientific Benchmarking of Parallel Computing Systems" (SC'15).

| File | What it is |
|---|---|
| `style.py` | Colours, fonts, figure sizes, axes style, heading, `save()` (PDF + PNG). Import it in every plot script. |
| `stats.py` | Median and its 95% confidence interval (nonparametric), speedup interval. |
| `speedup.py` | Speedup bars (log2 axis, 1x line, 95% CI whiskers, absolute times). Versions of one kernel, or a summary over kernels. |
| `roofline.py` | Roofline (Gflop/s over flop/B) with the GPU's bandwidth and compute roofs. |
| `ncu_counts.py` | Sums flops and DRAM bytes of one call from an Nsight Compute export, for `roofline.py`. |
| `examples/` | Input CSVs with real measurements (minife, cg) and the figures made from them. |

## Where the times come from

**Every time comes from the harness CLI's database, `canon.db`** (`hpcagent-bench run-framework ... --canon-db
profiling/canon.db --canon-run triton-<version>`, with validation): 1 warm-up call, 20 timed calls, fresh inputs with
new values before every call. `speedup.py --canon-db` and `roofline.py --canon-db` read the stored repetitions and
compute the medians and CIs themselves, so no time is ever typed in by hand. Do not time a version with your own
script or take a time from a profiler (torch.profiler, nsys, ncu slow the run down and see only part of the call).

A time in a CSV is only for something that cannot run in the CLI (a vendor library, another CUDA code). Measure it
the same way: fresh device copies of all inputs before each call, everything the call needs (conversions, setup,
analysis) inside the timed region, 1 warm-up and 20 timed calls, CUDA events around the whole call.

Everything runs on the login node (no GPU): `matplotlib` is in the repo's venv.

## Speedup plot

Input CSV (`examples/minife_versions.csv`): MEDIAN times, optionally with their 95% confidence intervals.

```csv
label,ms,ms_lo,ms_hi,baseline_ms,baseline_lo,baseline_hi
v0,15054.265,15053.153,15059.907,4701.824,4684.61,4738.865
```

One row per bar, drawn top to bottom in file order; the bar is `baseline_ms / ms`. Get `*_lo`/`*_hi` from your
repetitions with `stats.median_ci(reps)`; the whisker is the speedup interval `baseline_lo / ms_hi` ..
`baseline_hi / ms_lo` (conservative: if it excludes 1x, the difference is significant). Without the CI columns no
whiskers are drawn: then say in the caption why. Add a `group` column (e.g. the preset) for bars side by side with a
legend (`examples/cg_versions.csv`). For a summary over kernels use one row per kernel, each with its own baseline;
`--total` adds a row "sum of baseline times / sum of times" (never average the speedups themselves, Hoefler Rule 4).

Every bar shows its absolute time, and the baseline's time is in the heading (or the legend, or each label when
the baselines differ): a ratio is never shown without the absolute values (Hoefler Rule 1).

```bash
# from the harness database (the default way: validated triton-<version> runs vs a baseline run; medians and CIs
# from the 20 stored repetitions):
python team_plots/speedup.py --canon-db profiling/canon.db --kernel cg --preset M --preset XL \
    --baseline-run triton-v0 --baseline-name v0 --versions v0,v2,v3,v1 --title "CG, fp32, RTX 5060 Ti" \
    --out figures/cg_speedup
# from a CSV (only for times that cannot be in canon.db, see "Where the times come from"):
python team_plots/speedup.py team_plots/examples/minife_versions.csv --baseline-name Numba \
    --title "minife CG, XL, fp64, RTX 5060 Ti" --out figures/minife_speedup
```

![minife speedup](examples/minife_speedup.png)
![cg speedup](examples/cg_speedup.png)

## Roofline

Input CSV (`examples/minife_roofline.csv`): flops and DRAM bytes of ONE call per point. With `--canon-db` the time
of every version comes from canon.db (median and 95% CI of the validated `triton-<label>` run); the CSV columns
`ms,ms_lo,ms_hi` are only used for rows that are not in canon.db, and a row with neither is an error. The `.md`
table says for every row where its time came from.

```csv
label,flops,bytes,ms,ms_lo,ms_hi,executed_flops
v7,46819176254,322168390088,785.468,785.423,785.488,77557484106
```

In the example, `flops` are the USEFUL flops counted from the CG algorithm (the same 46.8 Gflop per call for every
version), `bytes` the DRAM traffic measured with Nsight Compute, and `ms` the median time per call. The CI is drawn
as a vertical whisker (here too small to see: say so in the caption). The extra column `executed_flops` (what ncu
counted) is not plotted; it is kept to show the gap (see the warning below). Extra columns are ignored.

Labels are placed automatically: each one at the nearest free spot around its point (with a thin leader line when
it had to move away), never overlapping another label, a point or the roof, and leader lines never cross. Points
whose markers overlap share one label ("v2a, v2b, v3"). If a label finds no free spot the script prints a warning.
Optional columns: `group` (colour per group, with a legend, e.g. several kernels in one roofline); `text` replaces
a label (`-` hides it); `dx`,`dy` force a label's offset in points.

Get flops and bytes from Nsight Compute: the `ncu` command is in `ncu_counts.py`'s docstring. Profile one call, then

```bash
python team_plots/ncu_counts.py myrun.csv --label v7 --precision fp64   # prints label,flops,bytes
python team_plots/roofline.py team_plots/examples/minife_roofline.csv --precision fp64 \
    --canon-db profiling/canon.db --kernel minife --preset XL \
    --title "minife CG, XL, RTX 5060 Ti" --out figures/minife_roofline
```

`ncu_counts.py` gives no time on purpose: ncu slows the run down, so the time comes from canon.db. The bytes are
DRAM traffic (after the caches). Write in the caption which precision you used.

> **Warning: Nsight Compute counts EXECUTED flops, not useful ones.** It counts every fp add / mul / FMA that any
> thread ran: lanes that compute the same value as other lanes (redundant work), padded or masked-off elements that
> still go through the arithmetic, recomputation, and the kernel's own index/reduction arithmetic in floating
> point. All of it is counted as many times as it ran. A kernel can then look compute-heavy and close to the
> compute roof while it is actually a slow, memory-bound kernel doing wasted work.
>
> Example (`examples/minife_roofline.csv`, columns `executed_flops` vs `flops`): minife v0 executes 5,105 Gflop
> per call, but the CG algorithm needs only 46.8 Gflop (109x less). With the ncu count, v0 would land at intensity
> 12.7 flop/B and 340 Gflop/s, next to the compute roof, although it is the SLOWEST version and memory-bound. With
> the useful flops (the figure below) it sits where it belongs: 0.12 flop/B, 3 Gflop/s, far below the DRAM roof.
>
> **Always do the theoretical analysis next to the measurement:**
> - Count the useful flops by hand from the algorithm (e.g. SpMV 2 x nnz, dot product 2n, axpy 2n per call) and
>   the compulsory DRAM bytes (every array read / written once per kernel).
> - Compare with ncu: `measured / theory` flops far above 1 means redundant or wasted work; bytes far above the
>   compulsory traffic means poor caching or re-reads. Explain any big gap in the text.
> - Plot the USEFUL flops (theory) for the performance a reader compares across versions; use the executed
>   count only to discuss the waste. Say in the caption which one the figure shows.

![minife roofline](examples/minife_roofline.png)

**Keep a roofline readable.** It shows *where* a kernel sits against the hardware limits, not every step of the
optimization (that is the speedup plot's job). Instead of every version:

- **Plot fewer points:** the baseline, the versions that changed the picture (a new bottleneck, a big jump), and the
  final one. `--only v0,v1b,v2b,v5,v8` draws just those; the `.md` table still lists every row. Put the full list
  in a table or the appendix, and say in the text why only these are shown (Hoefler Rule 2).
- **One roofline per question:** e.g. one for "where does each kernel end up" (final versions, `group` = kernel),
  not every version of every kernel in one figure.
- If two points still coincide, they share one label ("v4, v5"); say in the caption that they overlap.
- Do not use an inset or a zoomed second panel: it cuts the roof off or doubles the figure for a detail the table
  shows better.

```bash
python team_plots/roofline.py team_plots/examples/minife_roofline.csv --precision fp64 \
    --canon-db profiling/canon.db --kernel minife --preset XL \
    --only v0,v1b,v2b,v5,v8 --title "minife CG, XL, RTX 5060 Ti" --out figures/minife_roofline_selected
```

![minife roofline, selected versions](examples/minife_roofline_selected.png)

## Rules

Report template (Pueschel):

- **One-column plots only** (`style.size("column")`, 3.39 in = the template's 86 mm column; check it with
  `\the\columnwidth` and change `style.WIDTH` if it differs). `--width text` exists only for a justified exception.
  Do not scale figures in LaTeX: `\includegraphics` the PDF at its own size, so the fonts stay as designed.
- **Readable fonts, smaller than the text:** 8 pt, nothing below 7 pt (`style.FONT_SIZE`, `style.SMALL`).
- **Every plot answers one question.** State the question in the text, and the answer in the caption / discussion.
  Every plot is referenced and discussed.
- **Heading instead of a rotated y label:** bold title (kernel, preset, precision, GPU) and the plotted quantity with
  its unit on top (`style.heading`), as in the template's Fig. 1.
- **Vector graphics:** `style.save(fig, path)` writes the PDF for LaTeX (and a PNG for slides); never jpeg/png in
  the report.

Hoefler & Belli:

- **Medians with 95% confidence intervals**, not means (timings are not normally distributed). Plot the CI; if it is
  too narrow to see, say so in the caption ("95% CIs within 0.1%, not visible"). Compare versions by their
  intervals (Rules 5, 7, 12).
- **Never a ratio without absolute values**: the speedup plot always prints the times (Rule 1).
- **Do not average ratios**: summarize the times (`--total`), not the speedups (Rule 4).
- **Units**: flop, flop/s, B (byte), G = 10^9 (§2.1.2).
- **Report everything you measured**; if a figure shows a subset, say why (Rule 2).
- **Document the setup** in the text or caption (Rule 9): GPU, driver, CUDA / torch / Triton versions, preset and
  input, precision, number of repetitions and warm-up runs, how times were summarized (median), validated runs only.
- **Show bounds** where possible (Rule 11): the roofline's roofs, or a bandwidth bound in the text.

Style:

- **Colours follow the entity.** Use `style.color("triton")`, `style.color("numba")`, `style.PRESET["XL"]`.
  A new framework gets a new entry in `style.FRAMEWORK`, with a hue not yet used. Never more than 8 colours in
  one figure: fold the rest into "other" or split the figure.
- **Versions of one kernel are ordered:** use one hue, light to dark (`style.ramp(n)`), not 8 different colours.
- **One y-axis per plot.** Two quantities with different units go into two plots.
- **Log axes** for speedups and rooflines; label speedups as `2x`, not `200%`. No lines between measurements
  that are not a trend (Rule 12).
- Each script also writes a `.md` table of the plotted numbers (with CIs): put them in the report's table or
  appendix too.

## Adding things

- **Another GPU:** add it to `GPUS` in `roofline.py` (DRAM bandwidth, fp32 and fp64 peak).
- **Another plot type:** write it like `speedup.py`: read a CSV, call `style.use()`, `style.axes()`,
  `style.heading()`, `style.save()`, take colours from `style.py` only, and medians / CIs from `stats.py`.
