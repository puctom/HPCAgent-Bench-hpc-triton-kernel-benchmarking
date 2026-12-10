"""Speedup plot: horizontal bars of baseline_ms / ms, one row per label (version or kernel), log2 axis, 1x line,
with the 95% confidence interval as a whisker and the ABSOLUTE times always printed (Hoefler & Belli, Rule 1:
never report a ratio without the absolute values).

Works for both report questions:

* versions of ONE kernel against a baseline (rows v0, v1, ...);
* a summary over kernels (rows = kernels, each with its own baseline), optionally with a "total" row.

Input: a CSV with the columns

    label,ms,baseline_ms[,group][,ms_lo,ms_hi,baseline_lo,baseline_hi]

``ms`` / ``baseline_ms`` are MEDIAN times of the row and of what it is compared with; ``*_lo``/``*_hi`` their 95%
confidence intervals (``stats.median_ci`` of the repetitions). Without the CI columns no whiskers are drawn; then
say in the caption why (e.g. "CIs within 1%, not drawn"). Rows are drawn top to bottom in file order; a
``group`` column (e.g. the preset) draws the groups side by side with a legend. Or read the rows from the harness
database with ``--canon-db``: every validated ``triton-<version>`` run of the kernel against ``--baseline-run``,
medians and CIs from the stored repetitions.

    python team_plots/speedup.py team_plots/examples/minife_versions.csv --baseline-name Numba \
        --title "minife CG, XL, fp64, RTX 5060 Ti" --out figures/minife_speedup
    python team_plots/speedup.py --canon-db profiling/canon.db --kernel cg --preset M --preset XL \
        --baseline-run triton-v0 --baseline-name v0 --versions v0,v2,v3,v1 --out figures/cg_speedup

Writes <out>.pdf, <out>.png and <out>.md (the numbers, with CIs, in a table).
"""

import argparse
import csv
import json
import math
import pathlib
import sqlite3
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from team_plots import stats, style  # noqa: E402

CI_COLS = ("ms_lo", "ms_hi", "baseline_lo", "baseline_hi")


def read_csv(path: str) -> list[dict]:
    """Rows of the input CSV: floats for the times and CIs (None when absent), group '' without a group column."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["ms"], r["baseline_ms"] = float(r["ms"]), float(r["baseline_ms"])
        for k in CI_COLS:
            r[k] = float(r[k]) if r.get(k) else None
        r["group"] = r.get("group") or ""
    return rows


def read_canon(
    db: str, kernel: str, presets: list[str], baseline_run: str, versions: list[str] | None = None
) -> list[dict]:
    """Rows from the harness's canon table: each validated triton-<version> run of the kernel at each preset,
    against the baseline run at the same preset; medians and 95% CIs from the stored repetitions (reps_ms).
    ``versions`` picks and orders the versions; without it, every triton-* run in the order it was recorded."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)

    def summary(reps_json: str) -> tuple[float, float, float]:
        reps = json.loads(reps_json)
        return (stats.median(reps), *stats.median_ci(reps))

    rows = []
    for preset in presets:
        base = con.execute(
            "SELECT reps_ms FROM canon WHERE kernel=? AND preset=? AND run=? AND validated=1 ORDER BY ts_ms DESC",
            (kernel, preset, baseline_run),
        ).fetchone()
        if base is None:
            raise SystemExit(f"no validated {baseline_run!r} row for {kernel} {preset} in {db}")
        b = summary(base[0])
        found = {
            run.removeprefix("triton-"): reps
            for run, reps in con.execute(
                "SELECT run, reps_ms FROM canon WHERE kernel=? AND preset=? AND run LIKE 'triton-%' AND validated=1 "
                "AND reps_ms IS NOT NULL ORDER BY ts_ms",
                (kernel, preset),
            )
        }  # a rerun replaces the older row
        for v in versions or list(found):
            if v not in found:
                raise SystemExit(f"no validated run 'triton-{v}' for {kernel} {preset} in {db}")
            m = summary(found[v])
            rows.append(
                {
                    "label": v,
                    "ms": m[0],
                    "ms_lo": m[1],
                    "ms_hi": m[2],
                    "baseline_ms": b[0],
                    "baseline_lo": b[1],
                    "baseline_hi": b[2],
                    "group": preset if len(presets) > 1 else "",
                }
            )
    return rows


def fmt_ms(ms: float) -> str:
    """1,234 ms / 12.3 ms / 1.23 ms."""
    return f"{ms:,.0f} ms" if ms >= 100 else f"{ms:.1f} ms" if ms >= 10 else f"{ms:.2f} ms"


def fmt_x(s: float) -> str:
    """Speedup label: 12x, 6.2x, 0.31x."""
    return f"{s:.0f}×" if s >= 10 else f"{s:.2f}×" if s < 1 else f"{s:.1f}×"


def interval(r: dict) -> tuple[float, float] | None:
    """Conservative 95% interval of the row's speedup, or None without CI columns."""
    if any(r.get(k) is None for k in CI_COLS):
        return None
    return stats.ratio_ci((r["baseline_lo"], r["baseline_hi"]), (r["ms_lo"], r["ms_hi"]))


def plot(
    rows: list[dict], baseline_name: str, title: str = "", width: str = "column", total: bool = False
) -> plt.Figure:
    """The speedup figure. One bar per (label, group), anchored at 1x, so a slower row points left."""
    rows = [dict(r) for r in rows]
    labels = list(dict.fromkeys(r["label"] for r in rows))
    groups = list(dict.fromkeys(r["group"] for r in rows))
    if total:  # Rule 4: summarize the COSTS (sum of times), not the ratios
        labels.append("total")
        for g in groups:
            rs = [r for r in rows if r["group"] == g]
            rows.append(
                {
                    "label": "total",
                    "group": g,
                    "ms": sum(r["ms"] for r in rs),
                    "baseline_ms": sum(r["baseline_ms"] for r in rs),
                    **dict.fromkeys(CI_COLS),
                }
            )
    by = {(r["label"], r["group"]): r for r in rows}
    # One baseline per group (versions of one kernel): its time goes into the heading / legend. Several (a summary
    # over kernels): every bar label carries its own baseline time.
    base_of = {g: {r["baseline_ms"] for r in rows if r["group"] == g and r["label"] != "total"} for g in groups}
    shared = all(len(b) == 1 for b in base_of.values())
    colors = {g: style.color(g, i) if g else style.color("triton") for i, g in enumerate(groups)}

    row_h = 0.18 + 0.15 * (len(groups) - 1)  # inches per label: room for one text line per bar
    fig, ax = plt.subplots(figsize=(style.WIDTH[width], 0.55 + row_h * len(labels)))
    band = 0.8  # share of a row's height taken by its bars
    bar = band / len(groups)
    for gi, g in enumerate(groups):
        for li, lab in enumerate(labels):
            r = by.get((lab, g))
            if r is None:
                continue
            s = r["baseline_ms"] / r["ms"]
            y = -li + band / 2 - bar * (gi + 0.5)
            name = f"{g} ({baseline_name}: {fmt_ms(next(iter(base_of[g])))})" if g and shared else g
            ax.barh(
                y,
                s - 1,
                left=1,
                height=bar,
                color=colors[g],
                edgecolor="white",
                linewidth=0.8,
                label=name if li == 0 and g else None,
            )
            ci = interval(r)
            if ci is not None:
                ax.plot(ci, [y, y], color=style.TEXT2, linewidth=0.5, solid_capstyle="butt")
                ax.plot([ci[0], ci[0]], [y - bar * 0.22, y + bar * 0.22], color=style.TEXT2, linewidth=0.5)
                ax.plot([ci[1], ci[1]], [y - bar * 0.22, y + bar * 0.22], color=style.TEXT2, linewidth=0.5)
            end = max(s, 1, ci[1] if ci else 0)
            text = f"{fmt_x(s)}  {fmt_ms(r['ms'])}" + ("" if shared else f" vs {fmt_ms(r['baseline_ms'])}")
            # a fixed 3 pt gap after the bar / whisker; white background so grid lines never run through it
            ax.annotate(
                text,
                (end, y),
                xytext=(3, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=style.SMALL,
                color=style.TEXT,
                bbox={"fc": "white", "ec": "none", "pad": 0.4},
            )
    if total:
        ax.axhline(-(len(labels) - 1) + 0.5, color=style.AXIS, linewidth=0.5)

    ax.set_xscale("log", base=2)
    vals = [r["baseline_ms"] / r["ms"] for r in rows] + [x for r in rows if (c := interval(r)) for x in c]
    lo, hi = min(min(vals), 1), max(max(vals), 1)
    ax.set_xlim(lo / 1.3 if lo < 1 else 0.8, hi * (4.5 if not shared else 3.0))  # room for the value labels
    ticks = [2.0**k for k in range(math.floor(math.log2(lo)), math.ceil(math.log2(hi)) + 1)]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}×" if t >= 1 else f"1/{1 / t:g}×" for t in ticks])
    ax.axvline(1, color=style.TEXT2, linewidth=0.8)
    ax.set_yticks([-i for i in range(len(labels))], labels)
    ax.set_ylim(-len(labels) + 0.4, 0.6)
    style.axes(ax, grid="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    base_txt = f" ({fmt_ms(next(iter(base_of[''])))})" if groups == [""] and shared else ""
    ci_txt = ", 95% CI" if any(interval(r) for r in rows) else ""
    style.heading(ax, title, f"Speedup over {baseline_name}{base_txt} [median{ci_txt}]")
    if len(groups) > 1:
        # below the axis (no x label there), so it never covers a bar or its label
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(groups), handlelength=1, handleheight=0.8)
    warn_overlaps(fig)
    return fig


def warn_overlaps(fig: plt.Figure) -> None:
    """Print a warning if any two texts of the figure overlap (labels, ticks, heading, legend)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ax = fig.axes[0]
    texts = [t for t in ax.texts if t.get_text()] + [t for t in ax.get_yticklabels() if t.get_text()]
    if ax.get_legend() is not None:
        texts += ax.get_legend().get_texts()
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
    for i, (a, ba) in enumerate(boxes):
        for b, bb in boxes[i + 1 :]:
            if ba.overlaps(bb):
                print(
                    f"speedup: texts {a!r} and {b!r} overlap; make the figure taller or the labels shorter",
                    file=sys.stderr,
                )


def table(rows: list[dict], baseline_name: str) -> str:
    """The plotted numbers as a Markdown table (medians, CIs, speedup with its interval)."""
    lines = [
        f"| label | group | ms (95% CI) | {baseline_name} ms (95% CI) | speedup (interval) |",
        "|---|---|---:|---:|---:|",
    ]
    for r in rows:
        ci = interval(r)
        lines.append(
            f"| {r['label']} | {r['group']} | {r['ms']:.3f}"
            + (f" ({r['ms_lo']:.3f}–{r['ms_hi']:.3f})" if ci else "")
            + f" | {r['baseline_ms']:.3f}"
            + (f" ({r['baseline_lo']:.3f}–{r['baseline_hi']:.3f})" if ci else "")
            + f" | {r['baseline_ms'] / r['ms']:.2f}"
            + (f" ({ci[0]:.2f}–{ci[1]:.2f})" if ci else "")
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", help="label,ms,baseline_ms[,group][,ms_lo,ms_hi,baseline_lo,baseline_hi]")
    ap.add_argument("--canon-db", help="read the rows from this canon.db instead of a CSV")
    ap.add_argument("--kernel", help="with --canon-db: the kernel")
    ap.add_argument("--preset", action="append", help="with --canon-db: preset, repeatable (one group each)")
    ap.add_argument("--baseline-run", default="cpu-numba", help="with --canon-db: run of the baseline")
    ap.add_argument("--versions", help="with --canon-db: comma-separated versions to draw, in this order")
    ap.add_argument("--baseline-name", default="baseline", help="what the speedup is over, e.g. Numba or v0")
    ap.add_argument("--title", default="", help="bold first heading line: kernel, preset, precision, GPU")
    ap.add_argument("--width", choices=tuple(style.WIDTH), default="column")
    ap.add_argument("--total", action="store_true", help="add a row: sum of baseline times / sum of times")
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()
    if a.canon_db:
        if not a.kernel:
            ap.error("--canon-db needs --kernel")
        rows = read_canon(
            a.canon_db, a.kernel, a.preset or ["XL"], a.baseline_run, a.versions.split(",") if a.versions else None
        )
    elif a.csv:
        rows = read_csv(a.csv)
    else:
        ap.error("give a CSV or --canon-db")
    style.use()
    fig = plot(rows, a.baseline_name, a.title, a.width, a.total)
    style.save(fig, a.out)
    pathlib.Path(a.out).with_suffix(".md").write_text(table(rows, a.baseline_name))


if __name__ == "__main__":
    main()
