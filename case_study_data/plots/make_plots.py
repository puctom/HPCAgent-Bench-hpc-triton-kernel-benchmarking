# Runtime and measured-roofline figures per case-study kernel, from case_study.db (see README.md).

import argparse
import csv
import math
import pathlib
import sqlite3
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from team_plots import roofline, speedup, stats, style  # noqa: E402

from version_names import display_name  # noqa: E402  (the short names of the vX versions: edit them there)

DB = ROOT / "case_study_data" / "case_study.db"

#: Display name per kernel, for the figure titles.
NAMES = {
    "lavamd": "lavaMD",
    "qe_vloc_psi_k_acc": "QE vloc_psi",
    "minife": "miniFE CG",
    "sptrsv_level": "SpTRSV (level)",
    "seissol_tensor_contraction": "SeisSol contraction",
    "cloudsc_monolith": "CLOUDSC",
}
PRECISION = {"float32": "fp32", "float64": "fp64"}

#: Label and colour family (style.FRAMEWORK key) of each reference outside the Triton versions.
REFERENCE = {
    "numba-48c": ("Numba, 48-core CPU", "numba"),
    "cusparse-cg": ("cuSPARSE + cuBLAS CG", "cusparse"),
    "cusparse-spsv": ("cuSPARSE SpSV (analysis once)", "cusparse"),
    "cusparse-spsm-full": ("cuSPARSE SpSM (with analysis)", "cusparse"),
    "rodinia-cuda": ("Rodinia CUDA", "cuda"),
    "hecbench-cuda": ("HeCBench CUDA", "cuda"),
}
#: Shorter x tick labels of the references in the runtime figure (the legend says what they are).
SHORT = {
    "Numba, 48-core CPU": "Numba",
    "cuSPARSE + cuBLAS CG": "cuSPARSE CG",
    "cuSPARSE SpSV (analysis once)": "cuSPARSE SpSV",
    "cuSPARSE SpSM (with analysis)": "cuSPARSE SpSM",
}
NUMBA_REPEAT = 1  # the handoff's default Numba run (cpu-numba)
#: Versions left out of every figure: HeCBench's lavaMD CUDA kernel is the same code as Rodinia's and takes the same
#: time (both 2,728 ms median at XL), so only Rodinia is shown. Its numbers stay in the database.
OMIT = {("lavamd", "hecbench-cuda")}

#: Roofline labels the automatic placement finds no spot for: {kernel: {label: (text, dx, dy)}}, offsets in points
#: (roofline.py's text/dx/dy columns; text "-" draws no label, None the display name). Keyed by the version label.
LABELS = {
    "minife": {"v7": (None, 0, -18), "v8": (None, 8, -22), "v11": (None, -8, 43), "v12": (None, -5, 65)},  # None: the display name
    "qe_vloc_psi_k_acc": {  # five versions within a few pixels at ~3.7 flop/B: their labels as a column at ~11 flop/B
        "v8": (None, 41, -1),
        "v9": (None, 37, -7),
        "v4": (None, 39, -12),
        "xfill": (None, 41, -19),
        "v7": (None, 40, -24),
        "v0": (None, -8, 8),
        "v3": (None, 8, -4),
        "v2": (None, 8, -8),
        "v1": (None, -8, 8),
    },
    "seissol_tensor_contraction": {
        "sparsestiffness": ("sparsestiffness", 0, -16),
        "blocked": ("blocked", 0, -8),
        "densegemm": ("densegemm", 6, 0),
        "sparseflux": ("sparseflux, columnruns", 12, 17),  # the two points overlap
        "fourrows": ("fourrows", 6, 0),
        "columnruns": ("-", 0, 0),
    },
}

#: Time-breakdown groups per kernel: (group name, substrings of the Nsight kernel name), first match wins; a GPU
#: kernel matching none goes to "other GPU". A pattern starting with "=" must match the whole name. Kept to a few basic groups on purpose (a rough picture, not a profile).
GROUPS = {
    # HeCBench's force kernel is called just "md": matched exactly ("=md")
    "lavamd": [("force kernel", ("lavamd_kernel", "lavamd_fx", "lavamd_it", "kernel_gpu_cuda", "=md"))],
    "qe_vloc_psi_k_acc": [
        ("FFT (cuFFT)", ("regular_fft", "entrypoint_")),
        ("multiply by v", ("multiply_kernel",)),
        ("scatter / fill / gather", ("scatter_kernel", "fill_kernel", "inverse_kernel", "accumulate_kernel")),
    ],
    "minife": [
        ("SpMV (+ fused dot)", ("spmv",)),
        ("dot products", ("dot", "sum_")),
        ("vector updates", ("update_",)),
    ],
    "sptrsv_level": [("solve kernel", ("sptrsv_",))],
    "seissol_tensor_contraction": [
        ("stiffness", ("_stiffness", "_tensor_stiffness")),
        ("flux", ("_flux",)),
        ("stiffness + flux fused", ("_volume",)),
    ],
    "cloudsc_monolith": [("microphysics kernel", ("cloudsc_monolith_kernel",))],
}
OTHER_GPU, HOST = "other GPU", "host / launch gaps"
#: Segment colours: GPU groups in categorical hues not used for the solid reference bars (orange Numba, green
#: cuSPARSE), "other GPU" light grey, host time dark grey.
GROUP_COLORS = (style.VIOLET, style.AQUA, style.YELLOW, style.RED)
OTHER_COLOR, HOST_COLOR = "#c9c9c9", "#7a7a7a"


# (median of all calls, lowest per-job CI bound, highest per-job CI bound) over one or more jobs.
def summarize(jobs: list[list[float]]) -> tuple[float, float, float]:
    cis = [stats.median_ci(j) for j in jobs]
    return stats.median([x for j in jobs for x in j]), min(c[0] for c in cis), max(c[1] for c in cis)


# Every version of the kernel in story order (except OMIT), with its time summary.
def version_times(con: sqlite3.Connection, kernel: str) -> list[dict]:
    out = []
    for vid, label, kind, outcome in con.execute(
        "SELECT version_id, label, kind, outcome FROM version WHERE kernel=? ORDER BY ord", (kernel,)
    ):
        if (kernel, label) in OMIT:
            continue
        jobs = []
        for (run_id,) in con.execute(
            "SELECT run_id FROM run WHERE version_id=? AND status='ok' AND validated=1 AND later_call_validated=1 "
            "ORDER BY job_id",
            (vid,),
        ):
            jobs.append([ms for (ms,) in con.execute("SELECT ms FROM sample WHERE run_id=? ORDER BY idx", (run_id,))])
        if not jobs:
            raise SystemExit(f"{kernel} {label}: no validated timing run")
        out.append({"id": vid, "label": label, "kind": kind, "outcome": outcome, "t": summarize(jobs)})
    return out


# Baselines measured outside the harness (Numba: repeat NUMBA_REPEAT only; cuSPARSE: all repeats).
def baseline_times(con: sqlite3.Connection, kernel: str) -> list[dict]:
    out = []
    for bid, name in con.execute("SELECT baseline_id, name FROM baseline WHERE kernel=? ORDER BY baseline_id", (kernel,)):
        reps = [r for (r,) in con.execute("SELECT DISTINCT repeat_idx FROM baseline_sample WHERE baseline_id=?", (bid,))]
        if name.startswith("numba"):
            reps = [NUMBA_REPEAT]
        jobs = [
            [ms for (ms,) in con.execute(
                "SELECT ms FROM baseline_sample WHERE baseline_id=? AND repeat_idx=? ORDER BY idx", (bid, rep))]
            for rep in sorted(reps)
        ]
        out.append({"label": name, "t": summarize(jobs)})
    return out


def write_csv(path: pathlib.Path, rows: list[dict], cols: list[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# Shares of one call's time per GROUPS entry, other GPU and host (sum 1); None without a profile.
# GPU shares from the Nsight Compute capture (its times are a few % off, so only shares are used).
def breakdown(con: sqlite3.Connection, kernel: str, version_id: int, ms: float) -> dict[str, float] | None:
    times = con.execute(
        "SELECT m.gpu_kernel, m.value FROM profile_metric m JOIN profile p USING (profile_id) "
        "WHERE p.version_id=? AND m.metric='time_ns' AND m.gpu_kernel != '*'", (version_id,)).fetchall()
    if not times:
        return None
    names = [g for g, _ in GROUPS[kernel]] + [OTHER_GPU]
    ns = dict.fromkeys(names, 0.0)
    for gpu_kernel, t in times:
        group = next((g for g, pats in GROUPS[kernel] if any(
            gpu_kernel == p[1:] if p.startswith("=") else p in gpu_kernel for p in pats)), OTHER_GPU)
        ns[group] += t
    gpu_ms = sum(ns.values()) / 1e6
    host = max(0.0, 1 - gpu_ms / ms)
    out = {g: (1 - host) * t / 1e6 / gpu_ms for g, t in ns.items()}
    out[HOST] = host
    return out


# True if the convex polygons a and b intersect (separating axis test).
def _overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> bool:
    for poly in (a, b):
        for i in range(len(poly)):
            (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % len(poly)]
            nx, ny = y0 - y1, x1 - x0
            pa = [nx * x + ny * y for x, y in a]
            pb = [nx * x + ny * y for x, y in b]
            if max(pa) <= min(pb) or max(pb) <= min(pa):
                return False
    return True


# 45° value labels on the bar tops: slid right, then lifted until free (dotted guide to the bar);
# the y range grows until the highest label fits.
def place_tilted_labels(fig: plt.Figure, ax: plt.Axes, labels: list, tops: list[float], width: float,
                        ymax: float) -> None:
    pt = fig.dpi / 72
    c = math.cos(math.radians(45))
    guides: list = []
    for _ in range(8):
        ax.set_ylim(0, ymax)
        for g in guides:
            g.remove()
        guides = []
        fig.canvas.draw()
        rnd = fig.canvas.get_renderer()
        to_px = ax.transData.transform
        bars = []
        for x, top in enumerate(tops):
            (x0, y0), (x1, y1) = to_px((x - width / 2, 0)), to_px((x + width / 2, top))
            bars.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        placed: list = []
        for i, t in enumerate(labels):
            t.set_rotation(0)
            ext = t.get_window_extent(rnd)  # unrotated size of the text
            t.set_rotation(45)
            length, height = ext.width + 1 * pt, ext.height + 0.5 * pt  # incl. the white background
            bx, by = to_px((i, tops[i]))
            # candidates: first slide the start along the bar's top towards its right edge (up to 0.4 bar
            # widths), then lift; the first free position wins, so a label stays on its bar whenever possible
            half = (to_px((i + width / 2, 0))[0] - bx) * 0.8
            shifts = [half * k / 4 for k in range(5)]
            m = 1 * pt  # margin on every side, so labels never sit directly on each other
            ln, ht = length + 2 * m, height + 2 * m
            for lift in range(0, 600):
                for dx in shifts:
                    px, py = bx + dx, by + (2 + lift) * pt - 2 * m * c  # box corner incl. the margin
                    box = [(px, py), (px + ln * c, py + ln * c),
                           (px + ln * c - ht * c, py + ln * c + ht * c), (px - ht * c, py + ht * c)]
                    if not any(_overlap(box, bar) for j, bar in enumerate(bars) if j != i) and not any(
                            _overlap(box, q) for q in placed):
                        break
                else:
                    continue
                break
            t.xyann = (dx / pt, 2 + lift)
            placed.append(box)
            if lift > 3:  # moved up: a dotted grey guide from just above the bar (and its whisker) to the label,
                # styled unlike the solid, capped CI whisker
                guides.append(ax.annotate(
                    "", (i, tops[i]), xytext=(dx / pt, 2 + lift), textcoords="offset points",
                    arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#a0a0a0", "linestyle": (0, (1, 1.6)),
                                "shrinkA": 0, "shrinkB": 3, "connectionstyle": "arc3"}, zorder=4))
        fig.canvas.draw()
        high = max(ax.transData.inverted().transform(t.get_window_extent())[1][1] for t in labels)
        if high * 1.02 <= ymax:
            break
        ymax = high * 1.02


# Stacked runtime bars per version and reference, with time and speedup over the Triton baseline.
def runtime_figure(con: sqlite3.Connection, kernel: str, out: pathlib.Path, title: str) -> None:
    versions = version_times(con, kernel)
    base = next(v for v in versions if v["kind"] == "triton" and v["outcome"] == "baseline")
    bms, blo, bhi = base["t"]
    rows = []
    for v in versions:  # Triton versions first (story order), then the external codes
        fam = "triton" if v["kind"] == "triton" else REFERENCE[v["label"]][1]
        name = display_name(kernel, v["label"]) if v["kind"] == "triton" else REFERENCE[v["label"]][0]
        rows.append({"label": name, "version": v["label"], "family": fam, "t": v["t"],
                     "external": v["kind"] != "triton",
                     # profiled external codes (lavaMD's Rodinia CUDA) are split like the Triton versions
                     "split": breakdown(con, kernel, v["id"], v["t"][0])})
    rows.sort(key=lambda r: r["external"])
    for b in baseline_times(con, kernel):
        rows.append({"label": REFERENCE[b["label"]][0], "family": REFERENCE[b["label"]][1], "t": b["t"],
                     "external": True, "split": None})
    for r in rows:
        r.update(ms=r["t"][0], ms_lo=r["t"][1], ms_hi=r["t"][2], baseline_ms=bms, baseline_lo=blo, baseline_hi=bhi,
                 group="")
    seg_names = [g for g, _ in GROUPS[kernel]] + [OTHER_GPU, HOST]
    # drop groups that are (nearly) empty in every row, so the legend lists only what is visible
    seg_names = [g for g in seg_names if any(r["split"] and r["split"][g] >= 0.005 for r in rows)]
    for r in rows:
        for g in seg_names:
            r[f"share {g}"] = round(r["split"][g], 4) if r["split"] else ""
    cols = ["label", "version", "ms", "ms_lo", "ms_hi", "baseline_ms", "baseline_lo", "baseline_hi", "family"]
    write_csv(out.with_suffix(".csv"), rows, cols + [f"share {g}" for g in seg_names])

    colors = dict(zip([g for g, _ in GROUPS[kernel]], GROUP_COLORS, strict=False)) | {
        OTHER_GPU: OTHER_COLOR, HOST: HOST_COLOR}
    fig, ax = plt.subplots(figsize=style.size("column", 0.72))
    w = 0.72  # bar width (one version per x position)
    # A bar far longer than all others (vloc's Numba at 4 s vs 70-400 ms, miniFE's v0 at 15.5 s vs <= 4.7 s) would
    # squash the other bars on the linear axis: it is cut at CUT x the longest other bar, marked with "//"; its
    # breakdown keeps its shares within the cut bar, and its label still gives the real time.
    longest = lambda rs: max(r["ms_hi"] for r in rs)  # noqa: E731
    cut = {id(r) for r in rows if r["ms"] > 3 * longest([q for q in rows if q is not r])}
    top = longest([r for r in rows if id(r) not in cut])
    CUT = 1.15
    tops = []  # top of each bar incl. its whisker (data units), for placing the value labels
    for x, r in enumerate(rows):
        if id(r) in cut:
            end = CUT * top
            if r["split"] is None:
                ax.bar(x, end, width=w, color=style.color(r["family"]), edgecolor="white", linewidth=0.5)
            else:  # shares of the breakdown, scaled into the cut bar
                bottom = 0.0
                for g in seg_names:
                    ax.bar(x, r["split"][g] * end, bottom=bottom, width=w, color=colors[g], edgecolor="white",
                           linewidth=0.3)
                    bottom += r["split"][g] * end
            # the break mark: a white band across the bar's upper part
            ax.text(x, end * 0.8, "//", ha="center", va="center", fontsize=style.SMALL + 1,
                    color="white", fontweight="bold", bbox={"fc": "none", "ec": "none"})
        else:
            if r["split"] is None:  # no profile: one solid bar in the implementation's colour
                ax.bar(x, r["ms"], width=w, color=style.color(r["family"]), edgecolor="white", linewidth=0.5)
            else:
                bottom = 0.0
                for g in seg_names:
                    hgt = r["split"][g] * r["ms"]
                    ax.bar(x, hgt, bottom=bottom, width=w, color=colors[g], edgecolor="white", linewidth=0.3)
                    bottom += hgt
            # 95% CI of the median as a whisker at the bar's top
            ax.plot([x, x], [r["ms_lo"], r["ms_hi"]], color=style.TEXT2, linewidth=0.5)
            for v in (r["ms_lo"], r["ms_hi"]):
                ax.plot([x - w * 0.22, x + w * 0.22], [v, v], color=style.TEXT2, linewidth=0.5)
            end = max(r["ms"], r["ms_hi"])
        tops.append(end)
        # one line tilted 45°, starting at the top of the bar (moved up only if it would touch something)
        ax.annotate(
            f"{speedup.fmt_ms(r['ms'])} ({speedup.fmt_x(bms / r['ms'])})", (x, end), xytext=(0, 2),
            textcoords="offset points", ha="left", va="bottom", rotation=45, rotation_mode="anchor",
            fontsize=style.SMALL, color=style.TEXT, gid="value", zorder=5,
            bbox={"fc": "white", "ec": "none", "pad": 0.3},  # grid lines pass behind the label
        )
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_xticks(range(len(rows)), [SHORT.get(r["label"], r["label"]) for r in rows], rotation=45, ha="right",
                  rotation_mode="anchor")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 10 or v == 0 else f"{v:g}"))
    style.axes(ax, grid="y")
    ax.tick_params(axis="x", length=0)
    place_tilted_labels(fig, ax, [t for t in ax.texts if t.get_gid() == "value"], tops, w,
                        top * (CUT if cut else 1) * 1.06)
    style.heading(ax, title, f"Runtime per call [ms, median, 95% CI]; (×) = speedup over {display_name(kernel, base['label'])}")
    # Two legend blocks below the tick labels, so the parts of a GPU call are not listed next to whole
    # implementations: first the breakdown of the profiled GPU codes, then the references drawn as one solid bar.
    fig.canvas.draw()
    below = min(ax.transAxes.inverted().transform(t.get_window_extent())[0][1] for t in ax.get_xticklabels())
    kw = {"handlelength": 1, "handleheight": 0.8, "columnspacing": 1.0, "alignment": "left",
          "title_fontproperties": {"size": style.SMALL, "weight": "bold"}}
    parts = ax.legend(handles=[Patch(color=colors[g], label=g) for g in seg_names],
                      title="Where the time of a GPU call goes", loc="upper left", bbox_to_anchor=(-0.15, below - 0.03),
                      ncol=2 if len(seg_names) > 2 else len(seg_names), **kw)
    names = {"numba": "Numba, 48-core CPU", "cusparse": "cuSPARSE", "cuda": "CUDA"}
    solid = list(dict.fromkeys(r["family"] for r in rows if r["split"] is None))
    if solid:
        ax.add_artist(parts)
        fig.canvas.draw()
        y0 = ax.transAxes.inverted().transform(parts.get_window_extent())[0][1]  # bottom of the first block
        ax.legend(handles=[Patch(color=style.color(f), label=names[f]) for f in solid],
                  title="References, whole call (not profiled)", loc="upper left",
                  bbox_to_anchor=(-0.15, y0 + 0.04), ncol=len(solid), **kw)
    style.save(fig, out)
    plt.close(fig)

    bname = f"Triton {display_name(kernel, base['label'])}"
    md = speedup.table(rows, bname)
    md += (
        "\nMedian of all timed calls (3 jobs x 10 for every version and cuSPARSE; Numba: repeat "
        f"{NUMBA_REPEAT}, 20 calls). Interval: envelope of the per-job 95% CIs of the median; speedup interval = "
        "baseline_lo / ms_hi .. baseline_hi / ms_lo.\n"
    )
    md += "\n### Time breakdown (ms of the median call; rough, from the Nsight Compute capture)\n\n"
    md += "| label | " + " | ".join(seg_names) + " |\n|---|" + "---:|" * len(seg_names) + "\n"
    for r in rows:
        md += f"| {r['label']} | " + " | ".join(
            f"{r['split'][g] * r['ms']:.2f}" if r["split"] else "-" for g in seg_names) + " |\n"
    md += (
        "\nGPU groups: profiled GPU time per kernel name (GROUPS in make_plots.py), as shares of the median call. "
        "Host / launch gaps = median call time - profiled GPU time, floored at 0. The profiler locks the clocks, so "
        "this is a rough split, not a timing.\n"
    )
    out.with_suffix(".md").write_text(md)


# (executed flops in precision, DRAM bytes, tensor-pipe warp instructions) of the profiled call. Flops from the
# kernel-by-kernel profile; bytes from the whole-call range profile with warm caches (the *_call metrics).
def measured_counts(con: sqlite3.Connection, version_id: int, precision: str) -> tuple[float, float, float]:
    m = dict(con.execute(
        "SELECT metric, value FROM profile_metric JOIN profile USING (profile_id) "
        "WHERE version_id=? AND gpu_kernel='*'", (version_id,)).fetchall())
    p = precision
    flops = m[f"{p}_add"] + m[f"{p}_mul"] + 2 * m[f"{p}_fma"]
    return flops, m["dram_read_bytes_call"] + m["dram_write_bytes_call"], m.get("tensor_inst", 0.0)


# Slurm jobs behind a kernel's roofline counts: (kernel-by-kernel profile jobs, whole-call range profile jobs).
def profile_jobs(con: sqlite3.Connection, kernel: str) -> tuple[str, str]:
    kr = [str(j) for (j,) in con.execute(
        "SELECT DISTINCT job_id FROM profile JOIN version USING (version_id) WHERE kernel=? ORDER BY job_id",
        (kernel,))]
    rng = sorted(d.name for d in (ROOT / "case_study_data" / "raw" / "profile_range").iterdir()
                 if (d / kernel).is_dir())
    return ", ".join(kr), ", ".join(rng)


def roofline_figure(con: sqlite3.Connection, kernel: str, precision: str, out: pathlib.Path, title: str) -> None:
    versions = version_times(con, kernel)
    has_external = any(v["kind"] == "external" for v in versions)
    rows, notes = [], []
    for v in versions:
        flops, nbytes, tensor = measured_counts(con, v["id"], precision)
        if tensor:
            notes.append(f"{v['label']}: {tensor:.3g} tensor-pipe warp instructions, NOT in the flop count")
        name = display_name(kernel, v["label"]) if v["kind"] == "triton" else REFERENCE[v["label"]][0]
        rows.append({
            "label": name, "version": v["label"], "flops": flops, "bytes": nbytes, "ms": v["t"][0], "ms_lo": v["t"][1], "ms_hi": v["t"][2],
            "group": ("Triton" if v["kind"] == "triton" else "CUDA") if has_external else "",
        })
        if (o := LABELS.get(kernel, {}).get(v["label"])) is not None:
            rows[-1].update(text=name if o[0] is None else o[0], dx=o[1], dy=o[2])
    cols = ["label", "version", "flops", "bytes", "ms", "ms_lo", "ms_hi", "group", "text", "dx", "dy"]
    write_csv(out.with_suffix(".csv"), rows, cols)
    rows = roofline.read_csv(str(out.with_suffix(".csv")))
    gpu = roofline.GPUS["rtx5060ti"]
    fig = roofline.plot(rows, gpu, precision, title)
    ax = fig.axes[0]
    lo, hi = ax.get_xlim()
    if hi / lo > 2e3:  # over 3+ decades the 1-2-5 ticks run into each other ("10002000"): decades only
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=30))
    style.save(fig, out)
    plt.close(fig)
    md = roofline.table(rows, gpu, precision)
    kr, rng = profile_jobs(con, kernel)
    md += (
        f"\nMEASURED counts of one call: flops = executed {precision} add + mul + 2 x FMA (thread level, all kernels; "
        f"Nsight Compute kernel by kernel, job {kr}); bytes = DRAM read + write of the whole call with warm caches "
        f"(range replay, caches not flushed, job {rng}). Time: median of 3 jobs x 10 calls; whisker from the "
        "envelope of the per-job 95% CIs.\n"
    )
    if notes:
        md += "\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    out.with_suffix(".md").write_text(md)


def main() -> None:
    ap = argparse.ArgumentParser(description="Runtime and roofline figures per case-study kernel.")
    ap.add_argument("--out", default=str(ROOT / "case_study_data" / "figures"), help="output folder")
    a = ap.parse_args()
    outdir = pathlib.Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    style.use()
    for kernel, dtype in con.execute("SELECT kernel, datatype FROM kernel").fetchall():
        p = PRECISION[dtype]
        title = f"{NAMES[kernel]}, XL, {p}, RTX 5060 Ti"
        runtime_figure(con, kernel, outdir / f"{kernel}_runtime", title)
        roofline_figure(con, kernel, p, outdir / f"{kernel}_roofline", title)


if __name__ == "__main__":
    main()
