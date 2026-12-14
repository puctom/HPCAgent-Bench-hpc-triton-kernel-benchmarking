"""Roofline plot: performance (Gflop/s, G = 10^9) over arithmetic intensity (flop/B, B = DRAM byte), log-log, with the GPU's DRAM
bandwidth roof and its peak compute roof for the chosen precision.

Input: a CSV with the columns

    label,flops,bytes[,ms,ms_lo,ms_hi][,group][,text,dx,dy]

per point (one version or one kernel): ``flops`` and DRAM ``bytes`` of ONE call. Get them from Nsight Compute
(``ncu_counts.py`` sums them over all kernels of a call) or count them by hand from the algorithm. Optional:
``group`` colours the points by group (e.g. the kernel) with a legend. Labels are placed automatically
(``place_labels``); ``text`` replaces the drawn label ("-" draws none) and ``dx,dy`` force its offset in points.

Times: with ``--canon-db`` (the default way) the time of every row whose label is a version comes from the harness
CLI's database: the validated run ``triton-<label>`` of ``--kernel`` at ``--preset``, its median and the 95% CI of
the median from the stored repetitions. A CSV ``ms`` (median of one call) with ``ms_lo,ms_hi`` (its 95% CI,
stats.median_ci) is used only for rows that are not in canon.db (e.g. a library or another code measured with the
same protocol); it is an error for a row to have neither. The CI is drawn as a vertical whisker on the performance.

    python team_plots/roofline.py team_plots/examples/minife_roofline.csv --gpu rtx5060ti --precision fp64 \
        --canon-db profiling/canon.db --kernel minife --preset XL --out figures/minife_roofline

Writes <out>.pdf, <out>.png and <out>.md (intensity, Gflop/s, GB/s and % of the roof per point).
"""

import argparse
import csv
import json
import math
import pathlib
import sqlite3
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from team_plots import stats, style  # noqa: E402

#: Peak numbers per GPU: DRAM bandwidth (byte/s) and peak flop/s per precision. Add your GPU here.
#: RTX 5060 Ti: 448 GB/s; fp32 = 36 SMs x 128 lanes x 2 flop (FMA) x 2.572 GHz boost; fp64 = fp32 / 64.
GPUS = {
    "rtx5060ti": {
        "name": "RTX 5060 Ti",
        "bw": 448e9,
        "fp32": 36 * 128 * 2 * 2.572e9,
        "fp64": 36 * 128 * 2 * 2.572e9 / 64,
    },
}


def canon_times(db: str, kernel: str, preset: str) -> dict[str, tuple[float, float, float]]:
    """{version: (median ms, ci_lo, ci_hi)} of every validated ``triton-<version>`` run of ``kernel`` at ``preset``
    in the harness's canon.db (a rerun replaces the older row)."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = {}
    for run, reps_json in con.execute(
        "SELECT run, reps_ms FROM canon WHERE kernel=? AND preset=? AND run LIKE 'triton-%' AND validated=1 "
        "AND reps_ms IS NOT NULL ORDER BY ts_ms",
        (kernel, preset),
    ):
        reps = json.loads(reps_json)
        out[run.removeprefix("triton-")] = (stats.median(reps), *stats.median_ci(reps))
    return out


def read_csv(path: str, times: dict[str, tuple[float, float, float]] | None = None) -> list[dict]:
    """Rows of the input CSV with numeric flops / bytes / ms / dx / dy. ``times`` (from :func:`canon_times`)
    supplies ms / ms_lo / ms_hi of the rows whose label it contains; the others need ``ms`` in the CSV."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if times and r["label"] in times:
            r["ms"], r["ms_lo"], r["ms_hi"] = times[r["label"]]
            r["time_from"] = "canon.db"
        elif r.get("ms"):
            r["time_from"] = "CSV"
        else:
            raise SystemExit(f"row {r['label']!r}: no time (not in canon.db and no ms in the CSV)")
        for k in ("flops", "bytes", "ms"):
            r[k] = float(r[k])
        r["dx"], r["dy"] = float(r.get("dx") or 0), float(r.get("dy") or 0)
        r["group"] = r.get("group") or ""
        r["text"] = r.get("text") or r["label"]
        r["ai"] = r["flops"] / r["bytes"]
        r["gflops"] = r["flops"] / (r["ms"] / 1e3) / 1e9
        lo, hi = r.get("ms_lo"), r.get("ms_hi")  # a longer time is a LOWER performance
        r["gflops_ci"] = (
            (r["flops"] / (float(hi) / 1e3) / 1e9, r["flops"] / (float(lo) / 1e3) / 1e9) if lo and hi else None
        )
    return rows


def plot(
    rows: list[dict],
    gpu: dict,
    precision: str,
    title: str = "",
    width: str = "column",
    fractions: tuple[float, ...] = (),
) -> plt.Figure:
    """The roofline. Without groups the points are ordered versions: blue ramp light (first) -> dark (last)."""
    bw, peak = gpu["bw"], gpu[precision]
    ridge = peak / bw
    groups = list(dict.fromkeys(r["group"] for r in rows))
    if groups == [""]:
        colors = style.ramp(len(rows))
        color_of = {id(r): c for r, c in zip(rows, colors, strict=True)}
    else:
        gcol = {g: style.color(g, i) for i, g in enumerate(groups)}
        color_of = {id(r): gcol[r["group"]] for r in rows}

    fig, ax = plt.subplots(figsize=style.size(width, 0.7))
    ais = [r["ai"] for r in rows]
    perf = [r["gflops"] for r in rows]
    # the x range always includes the ridge, so both roofs and the bend are visible even when every point lies
    # to the right of it (otherwise the bandwidth roof and its label fall outside the axes)
    lims = (min(min(ais), ridge) / 2.5, max(max(ais), ridge) * 2.5, min(perf) / 2.5, peak / 1e9 * 2.5)
    xs, roof = panel(ax, rows, color_of, lims, bw, peak, precision, fractions)
    if groups != [""]:
        for g in groups:
            ax.plot([], [], "o", ms=3.2, color=style.color(g, groups.index(g)), mec="white", label=g)
        ax.legend(loc="lower right", handletextpad=0.2)

    style.heading(ax, title, f"Performance [{precision} Gflop/s, median]")
    # Roof labels; the bandwidth label is rotated to the roof's angle on screen.
    fig.canvas.draw()
    x0, x1 = lims[0], lims[1]
    # bandwidth-roof label in the empty stretch between the points and the ridge if there is room, else far left
    xa = max(ais) * 1.4 if max(ais) * 1.4 * 3 < ridge else x0 * 1.15
    p0, p1 = ax.transData.transform([(xa, xa * bw / 1e9), (xa * 10, xa * 10 * bw / 1e9)])
    angle = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    small = style.SMALL
    fixed = [
        ax.text(
            xa,
            xa * bw / 1e9 * 1.25,
            f"DRAM {bw / 1e9:.0f} GB/s",
            rotation=angle,
            rotation_mode="anchor",
            fontsize=small,
            color=style.TEXT2,
        ),
        ax.text(
            x1 / 1.1,
            peak / 1e9 * 1.12,
            f"{gpu['name']} {precision} peak {peak / 1e9:,.0f} Gflop/s",
            ha="right",
            fontsize=small,
            color=style.TEXT2,
        ),
    ]
    place_labels(fig, ax, rows, xs, roof, fixed, small)
    return fig


def panel(
    ax: plt.Axes,
    rows: list[dict],
    color_of: dict,
    lims: tuple[float, float, float, float],
    bw: float,
    peak: float,
    precision: str,
    fractions: tuple[float, ...],
) -> tuple[list[float], list[float]]:
    """Roofs, points and log axes of one panel within lims = (x0, x1, y0, y1). Returns the roof's sample points."""
    x0, x1, y0, y1 = lims
    xs = [x0 * (x1 / x0) ** (k / 300) for k in range(301)]
    roof = [min(peak, x * bw) / 1e9 for x in xs]
    ax.plot(xs, roof, color=style.TEXT, linewidth=1.0, zorder=2)
    for f in fractions:  # dotted lines at a fraction of the bandwidth roof
        ax.plot(xs, [min(peak, x * bw * f) / 1e9 for x in xs], color=style.TEXT2, linewidth=0.5, linestyle=":")
    for r in rows:
        if r["gflops_ci"]:
            ax.plot([r["ai"]] * 2, r["gflops_ci"], color=style.TEXT, linewidth=0.6, zorder=3.5)
        ax.plot(r["ai"], r["gflops"], "o", ms=3.6, color=color_of[id(r)], mec="white", mew=0.4, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    for axis in (ax.xaxis, ax.yaxis):  # plain numbers at 1, 2, 5 x 10^k
        axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=30))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(f"Arithmetic intensity [{precision} flop/B]")
    style.axes(ax, grid="both")
    return xs, roof


def merge_overlapping(rows: list[dict], pts: dict, dist: float) -> None:
    """Points whose markers overlap (closer than ``dist`` on screen, chained) cannot be told apart, so they get ONE
    label "a, b, c" at the top-most of them; the others get none. Rows with a forced position stay alone."""
    free = [r for r in rows if r["text"] != "-" and not (r["dx"] or r["dy"])]
    seen: set[int] = set()
    for r in free:
        if id(r) in seen:
            continue
        group, todo = [], [r]
        while todo:  # single-linkage: everything within dist of anything in the group
            q = todo.pop()
            if id(q) in seen:
                continue
            seen.add(id(q))
            group.append(q)
            x, y = pts[id(q)]
            todo += [o for o in free if id(o) not in seen and math.hypot(x - pts[id(o)][0], y - pts[id(o)][1]) < dist]
        if len(group) > 1:
            group.sort(key=lambda q: rows.index(q))  # names in file order
            top = max(group, key=lambda q: q["gflops"])
            text = ", ".join(q["text"] for q in group)
            for q in group:
                q["text"] = text if q is top else "-"


def place_labels(
    fig: plt.Figure, ax: plt.Axes, rows: list[dict], xs: list[float], roof: list[float], fixed: list, fontsize: float
) -> None:
    """Put every point's label at the nearest free spot: candidates on rings around the point (right and up
    first), the first one that overlaps no other label, point, roof label, roof line or legend and stays inside
    the axes. A label away from its point gets a thin leader line. ``dx``/``dy`` in the CSV force a position."""
    renderer = fig.canvas.get_renderer()
    pt = fig.dpi / 72  # display pixels per point
    to_disp = ax.transData.transform
    rows = [dict(r) for r in rows]  # the label texts change below; keep the caller's rows
    pts = {id(r): to_disp((r["ai"], r["gflops"])) for r in rows}
    merge_overlapping(rows, pts, 3.5 * pt)
    box = ax.get_window_extent(renderer)
    taken = [t.get_window_extent(renderer).expanded(1.05, 1.1) for t in fixed]
    if ax.get_legend() is not None:
        taken.append(ax.get_legend().get_window_extent(renderer))
    # obstacles as (x0, y0, x1, y1) in display pixels: every marker, and the roof line with 5 pt clearance (no label
    # on or right next to the roof)
    obstacles = [(x - 2.5 * pt, y - 2.5 * pt, x + 2.5 * pt, y + 2.5 * pt) for x, y in pts.values()]
    obstacles += [
        (x - 5 * pt, y - 5 * pt, x + 5 * pt, y + 5 * pt) for x, y in to_disp(list(zip(xs, roof, strict=True)))
    ]

    def hits(x0: float, y0: float, x1: float, y1: float) -> bool:
        return any(x0 < o[2] and x1 > o[0] and y0 < o[3] and y1 > o[1] for o in obstacles) or any(
            x0 < t.x1 and x1 > t.x0 and y0 < t.y1 and y1 > t.y0 for t in taken
        )

    def leader(own: dict, end: tuple[float, float]) -> list[tuple[float, float]]:
        """Sample points along the leader line, without the stretch inside the own marker."""
        (x, y), (u, v) = pts[id(own)], end
        return [(x + (u - x) * k / 16, y + (v - y) * k / 16) for k in range(3, 16)]

    segments: list[tuple[tuple[float, float], tuple[float, float]]] = []  # leader lines drawn so far

    def crosses(p1: tuple, p2: tuple, q1: tuple, q2: tuple) -> bool:
        """True if the segments p1-p2 and q1-q2 intersect (orientation test)."""

        def orient(a: tuple, b: tuple, c: tuple) -> float:
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        d1, d2 = orient(q1, q2, p1), orient(q1, q2, p2)
        d3, d4 = orient(p1, p2, q1), orient(p1, p2, q2)
        return d1 * d2 < 0 and d3 * d4 < 0

    def free(bb: object, own: dict, end: tuple[float, float] | None) -> bool:
        if bb.x0 < box.x0 or bb.x1 > box.x1 or bb.y0 < box.y0 or bb.y1 > box.y1:
            return False
        if hits(bb.x0, bb.y0, bb.x1, bb.y1):
            return False
        if end is None:  # no leader: the label must be nearer to its own point than to any other
            cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
            gap = math.hypot(cx - pts[id(own)][0], cy - pts[id(own)][1])
            return not any(math.hypot(cx - x, cy - y) < gap for q, (x, y) in pts.items() if q != id(own))
        # a leader line must not cross another leader, another label, or run through another marker
        if any(crosses(pts[id(own)], end, a, b) for a, b in segments):
            return False
        others = [o for q, o in pts.items() if q != id(own)]
        for x, y in leader(own, end):
            if any(t.contains(x, y) for t in taken):
                return False
            if any(abs(x - u) < 4 * pt and abs(y - v) < 4 * pt for u, v in others):
                return False
        return True

    def crowd(r: dict) -> int:  # neighbours within 25 pt: crowded points choose first
        x, y = pts[id(r)]
        return sum(math.hypot(x - u, y - v) < 25 * pt for u, v in pts.values())

    angles = (
        0,
        30,
        -30,
        60,
        -60,
        90,
        -90,
        150,
        -150,
        180,
        120,
        -120,
        15,
        -15,
        45,
        -45,
        75,
        -75,
        105,
        -105,
        135,
        -135,
        165,
        -165,
    )
    rings = [(rad, ang) for rad in (6, 10, 15, 21, 28, 36, 45, 55, 66) for ang in angles]
    unplaced = []
    # crowded points first; within equally crowded ones top to bottom, so their labels stack in the same order
    for r in sorted(rows, key=lambda r: (crowd(r), r["gflops"]), reverse=True):
        if r["text"] == "-":
            continue
        forced = r["dx"] or r["dy"]
        options = [(math.hypot(r["dx"], r["dy"]), math.degrees(math.atan2(r["dy"], r["dx"])))] if forced else rings
        for rad, ang in options:
            c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            ha = "left" if c > 0.3 else "right" if c < -0.3 else "center"
            va = "bottom" if s_ > 0.3 else "top" if s_ < -0.3 else "center"
            with_leader = rad > 7
            args = {
                "xytext": (rad * c, rad * s_),
                "textcoords": "offset points",
                "ha": ha,
                "va": va,
                "fontsize": fontsize,
                "color": style.TEXT,
                "zorder": 5,
            }
            # test the text alone: with a leader line its extent would include the line (and touch its own point)
            t = ax.annotate(r["text"], (r["ai"], r["gflops"]), **args)
            bb = t.get_window_extent(renderer).padded(3 * pt)  # at least 3 pt of space around every label
            # matplotlib draws the leader from the point towards the CENTRE of the text box
            tb = t.get_window_extent(renderer)
            end = ((tb.x0 + tb.x1) / 2, (tb.y0 + tb.y1) / 2) if with_leader else None
            if forced or free(bb, r, end):
                taken.append(bb)
                if end is not None:  # draw the leader; later labels must not sit on it
                    t.remove()
                    line = {"arrowstyle": "-", "lw": 0.4, "color": style.TEXT2, "shrinkA": 0.5, "shrinkB": 2.0}
                    ax.annotate(r["text"], (r["ai"], r["gflops"]), arrowprops=line, **args)
                    obstacles.extend((u - pt, v - pt, u + pt, v + pt) for u, v in leader(r, end))
                    segments.append((pts[id(r)], end))
                break
            t.remove()
        else:
            unplaced.append(r["text"])
    if unplaced:
        print(
            f"roofline: no free spot for the labels {unplaced}: draw fewer points (--only) or place them with "
            "the CSV columns text/dx/dy",
            file=sys.stderr,
        )


def table(rows: list[dict], gpu: dict, precision: str) -> str:
    """Per point: intensity, Gflop/s, achieved DRAM GB/s and the share of the roof at its intensity."""
    bw, peak = gpu["bw"], gpu[precision]
    lines = [
        f"Roofline: {gpu['name']}, {precision} peak {peak / 1e9:,.0f} Gflop/s, DRAM {bw / 1e9:.0f} GB/s (G = 10^9)",
        "",
        "| label | group | ms (median) | time from | Gflop | GB | flop/B | Gflop/s | GB/s | % of roof |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        roof = min(peak, r["ai"] * bw) / 1e9
        gbs = r["bytes"] / (r["ms"] / 1e3) / 1e9
        lines.append(
            f"| {r['label']} | {r['group']} | {r['ms']:.3f} | {r['time_from']} | {r['flops'] / 1e9:.2f} | "
            f"{r['bytes'] / 1e9:.2f} | {r['ai']:.4f} | {r['gflops']:.2f} | {gbs:.1f} | "
            f"{100 * r['gflops'] / roof:.0f}% |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="label,flops,bytes[,ms,ms_lo,ms_hi][,group][,text,dx,dy]")
    ap.add_argument("--canon-db", help="take the times of the versions from this canon.db (the harness CLI's)")
    ap.add_argument("--kernel", help="with --canon-db: the kernel")
    ap.add_argument("--preset", default="XL", help="with --canon-db: the preset (default XL)")
    ap.add_argument("--gpu", choices=tuple(GPUS), default="rtx5060ti")
    ap.add_argument("--precision", choices=("fp32", "fp64"), required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--width", choices=tuple(style.WIDTH), default="column")
    ap.add_argument("--fractions", default="", help="e.g. 0.5,0.25: dotted lines at these shares of the DRAM roof")
    ap.add_argument("--only", help="comma-separated labels to draw (the .md table still lists every row)")
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()
    if a.canon_db and not a.kernel:
        ap.error("--canon-db needs --kernel")
    rows = read_csv(a.csv, canon_times(a.canon_db, a.kernel, a.preset) if a.canon_db else None)
    gpu = GPUS[a.gpu]
    style.use()
    fractions = tuple(float(f) for f in a.fractions.split(",") if f)
    shown = rows
    if a.only:
        keep = a.only.split(",")
        missing = set(keep) - {r["label"] for r in rows}
        if missing:
            ap.error(f"--only: no rows {sorted(missing)}")
        shown = [r for r in rows if r["label"] in keep]
    fig = plot(shown, gpu, a.precision, a.title, a.width, fractions)
    style.save(fig, a.out)
    pathlib.Path(a.out).with_suffix(".md").write_text(table(rows, gpu, a.precision))


if __name__ == "__main__":
    main()
