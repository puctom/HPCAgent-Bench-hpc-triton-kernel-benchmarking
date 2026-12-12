"""Tables + plots for the vloc_psi_k_acc Triton variants, from the harness ledger (results/ledger.db) and the
dev-loop JSON lines (results/vloc_logs/*.jsonl). Login node (CPU only), from the repo root:
    uv run python <this folder>/report.py --canon             # latest validated triton-<v> runs in profiling/canon.db
    uv run python <this folder>/report.py --list              # sessions (stamps) recorded by bench.sh before 2026-12-10
    uv run python <this folder>/report.py --session latest    # console table + results/vloc/session_<stamp>.png
    uv run python <this folder>/report.py                     # the 2026-12-03 write-up -> results/vloc/README.md + plots
Run labels written by vloc_bench.sh: vloc-<preset>-<stamp>/<variant>. Times are the harness's device medians
(CUDA events, inputs already on the GPU); spread = IQR of the timed samples (warm-up excluded).
"""

import argparse
import collections
import json
import pathlib
import sqlite3
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[6]
DB = REPO / "results/ledger.db"
OUT = REPO / "results/vloc"  # results/ is git-ignored
LOGS = REPO / "results/vloc_logs"
FINAL = {"S": "20261203-011921", "M": "20261203-011921", "fuzzed": "20261203-011921", "L": "20261203-011921",
         "XL": "20261203-012219"}
TRIED = "20261203-011150"  # v2, v2b, fill, v5 (old chunk rule; fp64 path identical)
H2H = "20261203-011421"  # v4 vs v5 interleaved x3
PRESETS = ["S", "M", "fuzzed", "L", "XL"]
SIZES = {"S": "ngrid 12, m 5", "M": "ngrid 27, m 27", "fuzzed": "ngrid 50, m 56 (draw 0)", "L": "ngrid 60, m 145",
         "XL": "ngrid 132, m 225"}
KEPT = ["v0_baseline", "v1_batched", "v3_nonorm", "v4_l2chunk", "v5_lean"]
LABEL = {"v0_baseline": "v0 baseline", "v1_batched": "v1 batched", "v3_nonorm": "v3 no norm pass",
         "v4_l2chunk": "v4 L2 chunks", "v5_lean": "v5 lean host", "v2_pruned": "v2 pruned 3x1D",
         "v2b_pruned_slab": "v2b pruned 1D+2D", "x_fill_failed": "fused fill"}
# categorical slots in fixed order (reference palette, light mode); colour follows the variant
COL = {"v0_baseline": "#257de0", "v1_batched": "#f47230", "v3_nonorm": "#00b894", "v4_l2chunk": "#f2a600",
       "v5_lean": "#ee7fac", "v2_pruned": "#008a17", "v2b_pruned_slab": "#6a4ce2", "x_fill_failed": "#ec4647"}
INK, MUTE, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def rows():
    c = sqlite3.connect(DB)
    q = """SELECT m.measurement_id, m.run, m.preset, m.median_ms, m.validated, m.sources FROM measurements m
           WHERE m.run LIKE 'vloc-%' AND m."column" = 'triton' ORDER BY m.started_at"""
    out = []
    for mid, run, preset, med, val, src in c.execute(q):
        head, variant = run.split("/")
        stamp = head.split("-", 2)[2]
        samples = [r[0] for r in c.execute(
            "SELECT device_ms FROM timing_samples WHERE measurement_id = ? ORDER BY sample_index", (mid,)) if r[0]]
        sha = next((v for k, v in json.loads(src).items() if k.endswith("_triton.py")), "") or ""
        out.append(dict(preset=preset, stamp=stamp, variant=variant, median=med, validated=val, samples=samples,
                        sha=sha[:12]))
    return out


def iqr(s):
    if len(s) < 4:
        return (min(s), max(s)) if s else (None, None)
    q = statistics.quantiles(s, n=4)
    return q[0], q[2]


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTE)
    ax.tick_params(colors=MUTE, labelcolor=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fmt(t):
    return f"{t:,.0f}" if t >= 100 else f"{t:.1f}" if t >= 10 else f"{t:.2f}" if t >= 1 else f"{t:.3f}"


def session(R, stamp):
    """Console table (preset x variant: median [IQR], validated) and one bar chart per preset for one bench.sh run."""
    stamps = sorted({r["stamp"] for r in R})
    if not stamps:
        raise SystemExit(f"no vloc-* triton rows in {DB}; run bench.sh first")
    stamp = stamps[-1] if stamp == "latest" else stamp
    S = [r for r in R if r["stamp"] == stamp]
    if not S:
        raise SystemExit(f"no rows for session {stamp}; --list shows the recorded ones")
    presets = [p for p in PRESETS if any(r["preset"] == p for r in S)]
    variants = list(dict.fromkeys(r["variant"] for r in S))
    last = {(r["preset"], r["variant"]): r for r in S}  # a repeated (preset, variant) keeps its last run
    print(f"session {stamp}: device ms per call, median [IQR]; 'ok' = validated against the compiled reference\n")
    w = max(len(v) for v in variants) + 2
    print(f"{'preset':8s}" + "".join(f"{v:>{max(w, 24)}s}" for v in variants) + "   v0 / best")
    for p in presets:
        line = f"{p:8s}"
        for v in variants:
            r = last.get((p, v))
            if r:
                q1, q3 = iqr(r["samples"])
                cell = f"{fmt(r['median'])} [{fmt(q1)}-{fmt(q3)}] {'ok' if r['validated'] else 'FAIL'}" if q1 else "?"
            else:
                cell = "-"
            line += f"{cell:>{max(w, 24)}s}"
        base = last.get((p, "v0_baseline"))
        others = [last[(p, v)]["median"] for v in variants if v != "v0_baseline" and (p, v) in last]
        line += f"   {base['median'] / min(others):.2f}x" if base and others else ""
        print(line)
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, len(presets), figsize=(max(7.5, 2.6 * len(presets) + 1), 3.8), squeeze=False)
    for ax, p in zip(axs[0], presets):
        vs = [v for v in variants if (p, v) in last]
        ts = [last[(p, v)]["median"] for v in vs]
        bars = ax.bar(range(len(vs)), ts, color=[COL.get(v, MUTE) for v in vs], width=0.72, edgecolor="white",
                      linewidth=2)
        for b, t in zip(bars, ts):
            ax.text(b.get_x() + b.get_width() / 2, t, fmt(t), ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks([])
        ax.set_title(f"{p}  ({SIZES[p].split(' (')[0]})", fontsize=9.5, color=INK)
        ax.set_ylim(0, max(ts) * 1.15)
        style(ax)
    axs[0][0].set_ylabel("ms per call (device, median)", color=INK, fontsize=9)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=COL.get(v, MUTE)) for v in variants],
               [LABEL.get(v, v) for v in variants], loc="upper center", ncol=min(len(variants), 5 if len(presets) > 2 else 3), frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    out = OUT / f"session_{stamp}.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"\nplot: {out}")


CANON_LABELS = ["v0", "v1", "v3", "v4", "v5", "v2", "v2b", "xfill"]


def canon(db):
    """Console table from the team canon.db (bench.sh since 2026-12-10): per preset and version the median of the
    stored repetitions with its 95% CI (team_plots.stats, Hoefler & Belli), and the speedup over v0."""
    sys.path.insert(0, str(REPO))
    from team_plots import stats

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    got = {}
    for preset, run, reps, ts in con.execute(
        "SELECT preset, run, reps_ms, ts_ms FROM canon WHERE kernel='qe_vloc_psi_k_acc' AND run LIKE 'triton-%' "
        "AND validated=1 AND reps_ms IS NOT NULL ORDER BY ts_ms"
    ):
        got[(preset, run.removeprefix("triton-"))] = json.loads(reps)  # a rerun replaces the older row
    labels = [v for v in CANON_LABELS if any(k[1] == v for k in got)]
    print(f"{db}: median ms [95% CI], n reps; speedup = v0 median / median\n")
    print(f"{'preset':8s}" + "".join(f"{v:>28s}" for v in labels))
    for p in PRESETS:
        if not any(k[0] == p for k in got):
            continue
        line, base = f"{p:8s}", got.get((p, "v0"))
        for v in labels:
            r = got.get((p, v))
            if not r:
                line += f"{'-':>28s}"
                continue
            m, (lo, hi) = stats.median(r), stats.median_ci(r)
            sp = f" {stats.median(base) / m:.2f}x" if base else ""
            line += f"{fmt(m) + ' [' + fmt(lo) + '-' + fmt(hi) + ']' + sp:>28s}"
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", help="'latest' or a bench.sh stamp (YYYYmmdd-HHMMSS): table + plot of that run")
    ap.add_argument("--list", action="store_true", help="list recorded sessions")
    ap.add_argument("--canon", nargs="?", const=str(REPO / "profiling/canon.db"), help="table from the team canon.db")
    a = ap.parse_args()
    if a.canon:
        return canon(a.canon)
    R = rows()
    if a.list:
        for st in sorted({r["stamp"] for r in R}):
            sr = [r for r in R if r["stamp"] == st]
            print(st, " presets:", " ".join(sorted({r["preset"] for r in sr})), " variants:",
                  " ".join(dict.fromkeys(r["variant"] for r in sr)))
        return
    if a.session:
        return session(R, a.session)
    if not any(FINAL.get(r["preset"]) == r["stamp"] for r in R):
        raise SystemExit("the 2026-12-03 sessions are not in this ledger; use --session latest for your own runs")
    OUT.mkdir(parents=True, exist_ok=True)
    final = {(r["preset"], r["variant"]): r for r in R if FINAL.get(r["preset"]) == r["stamp"]}
    tried = {(r["preset"], r["variant"]): r for r in R if r["stamp"] == TRIED}
    h2h = collections.defaultdict(list)
    for r in R:
        if r["stamp"] == H2H:
            h2h[(r["preset"], r["variant"])].append(r)
    md = ["# vloc_psi_k_acc: Triton variants on the RTX 5060 Ti (fp64)", "",
          "Harness runs (`run-framework -f triton -b vloc_psi_k_acc -d float64`), every row validated against the "
          "compiled reference (first call and a later call). Device time, median of the timed samples [IQR]; "
          "inputs already on the GPU. Source: `results/ledger.db`, run labels `vloc-<preset>-<stamp>/<variant>`.", ""]
    md += ["## Chosen set, one session per preset group", "",
           "| Preset | Size | " + " | ".join(LABEL[v] for v in KEPT) + " | v5 vs v0 |",
           "|---|---|" + "---|" * (len(KEPT) + 1)]
    csv = ["preset,stamp,variant,sha,median_ms,q1_ms,q3_ms,n,validated"]
    data = {"final": {}, "tried": {}, "h2h": {}, "sizes": SIZES}
    for p in PRESETS:
        cells = []
        for v in KEPT:
            r = final.get((p, v))
            if not r:
                cells.append("–")
                continue
            q1, q3 = iqr(r["samples"])
            cells.append(f"{fmt(r['median'])} [{fmt(q1)}–{fmt(q3)}]")
            data["final"].setdefault(p, {})[v] = dict(median=r["median"], q1=q1, q3=q3, n=len(r["samples"]),
                                                      sha=r["sha"], validated=r["validated"])
        base, best = final.get((p, "v0_baseline")), final.get((p, "v5_lean"))
        sp = f"**{base['median'] / best['median']:.2f}×**" if base and best else "–"
        md.append(f"| {p} | {SIZES[p]} | " + " | ".join(cells) + f" | {sp} |")
    for r in R:
        q1, q3 = iqr(r["samples"])
        csv.append(f"{r['preset']},{r['stamp']},{r['variant']},{r['sha']},{r['median']},{q1},{q3},"
                   f"{len(r['samples'])},{r['validated']}")
    md += ["", "Times in ms. v5 differs from v4 only in host-side op count; single-session v4/v5 differences at S/M are "
           "noise-level (see the M row), the interleaved head-to-head below is the comparison to trust.", ""]

    md += ["## Tried directions (session " + TRIED + "), relative to v4 in the final session", "",
           "| Preset | " + " | ".join(LABEL[v] for v in ["v2_pruned", "v2b_pruned_slab", "x_fill_failed"]) + " |",
           "|---|---|---|---|"]
    for p in ["S", "M", "fuzzed", "L"]:
        ref = final[(p, "v4_l2chunk")]["median"]
        cells = []
        for v in ["v2_pruned", "v2b_pruned_slab", "x_fill_failed"]:
            r = tried.get((p, v))
            cells.append(f"{fmt(r['median'])} ({r['median'] / ref:.2f}× v4)" if r else "–")
            if r:
                data["tried"].setdefault(p, {})[v] = dict(median=r["median"], vs_v4=r["median"] / ref)
        md.append(f"| {p} | " + " | ".join(cells) + " |")

    md += ["", "## v4 vs v5 head-to-head (session " + H2H + ", interleaved 3× each, 20 samples per run)", "",
           "| Preset | v4 median (pooled) | v5 median (pooled) | v5 / v4 |", "|---|---|---|---|"]
    for p in ["S", "M", "fuzzed", "L"]:
        a = [x for r in h2h[(p, "v4_l2chunk")] for x in r["samples"]]
        b = [x for r in h2h[(p, "v5_lean")] for x in r["samples"]]
        if a and b:
            ma, mb = statistics.median(a), statistics.median(b)
            md.append(f"| {p} | {fmt(ma)} (n={len(a)}) | {fmt(mb)} (n={len(b)}) | {mb / ma:.3f} |")
            data["h2h"][p] = dict(v4=ma, v5=mb)

    # ---- plot 1: times per preset (small multiples, own y scale each)
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.4))
    for ax, p in zip(axs, PRESETS):
        vs = [v for v in KEPT if (p, v) in final]
        ts = [final[(p, v)]["median"] for v in vs]
        bars = ax.bar(range(len(vs)), ts, color=[COL[v] for v in vs], width=0.72, edgecolor="white", linewidth=2)
        for b, t in zip(bars, ts):
            ax.text(b.get_x() + b.get_width() / 2, t, fmt(t), ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks([])
        ax.set_title(f"{p}  ({SIZES[p].split(' (')[0]})", fontsize=9.5, color=INK)
        ax.set_ylim(0, max(ts) * 1.15)
        style(ax)
    axs[0].set_ylabel("ms per call (device, median)", color=INK, fontsize=9)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=COL[v]) for v in KEPT], [LABEL[v] for v in KEPT], loc="upper center",
               ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "vloc_times.png", dpi=160)
    plt.close(fig)

    # ---- plot 2: speedup over v0 per preset
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = range(len(PRESETS))
    for v in KEPT[1:]:
        sp = [final[(p, "v0_baseline")]["median"] / final[(p, v)]["median"] for p in PRESETS]
        ax.plot(x, sp, marker="o", ms=7, lw=2, color=COL[v], label=LABEL[v], markeredgecolor="white", markeredgewidth=2)
        if v == "v5_lean":
            for i, s in enumerate(sp):
                ax.annotate(f"{s:.1f}×", (i, s), textcoords="offset points", xytext=(8, -3), fontsize=8.5, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(list(x), [f"{p}\n{SIZES[p].split(' (')[0]}" for p in PRESETS], fontsize=8.5)
    ax.set_ylabel("speedup over v0 (log)", color=INK, fontsize=9)
    ax.axhline(1, color=MUTE, lw=1)
    style(ax)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "vloc_speedup.png", dpi=160)
    plt.close(fig)

    # ---- plot 3: tried directions relative to v4
    fig, ax = plt.subplots(figsize=(7, 3.6))
    tv = ["v2_pruned", "v2b_pruned_slab", "x_fill_failed"]
    ps = ["S", "M", "fuzzed", "L"]
    w = 0.26
    for i, v in enumerate(tv):
        vals = [data["tried"][p][v]["vs_v4"] for p in ps]
        ax.bar([j + (i - 1) * w for j in range(len(ps))], vals, width=w, color=COL[v], label=LABEL[v],
               edgecolor="white", linewidth=2)
    ax.axhline(1, color=INK, lw=1)
    ax.text(len(ps) - 0.5, 1.02, "v4 = 1", fontsize=8, color=MUTE, ha="right", va="bottom")
    ax.set_xticks(range(len(ps)), ps)
    ax.set_ylabel("time relative to v4 (>1 = slower)", color=INK, fontsize=9)
    style(ax)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(OUT / "vloc_tried.png", dpi=160)
    plt.close(fig)

    # ---- plot 4: where one call's time goes at L. GPU busy time per stage from torch.profiler (one call; v1/v3/v4:
    # results/vloc_logs/final_prof.log, v0/v5: prof_v0.log); "GPU idle" = harness device time (final session)
    # minus the profiled busy time: the GPU waiting for the host to issue the next op.
    stages = ["cuFFT", "torch scale + copy passes", "v multiply", "gather-accumulate", "zero-fill", "scatter",
              "GPU idle (waiting for host)"]
    prof = {"v0_baseline": [37.52, 3.92, 1.22, 1.41, 0.47, 0.91], "v1_batched": [33.03, 5.21, 2.65, 1.16, 1.16, 0.97],
            "v3_nonorm": [33.11, 0, 2.62, 1.15, 1.16, 0.97], "v4_l2chunk": [33.60, 0, 1.14, 0.84, 0.45, 0.70],
            "v5_lean": [33.66, 0, 1.13, 0.89, 0.46, 0.72]}
    for v, a in prof.items():
        a.append(round(max(final[("L", v)]["median"] - sum(a), 0), 2) if ("L", v) in final else 0)
    scol = ["#257de0", "#ec4647", "#00b894", "#f2a600", "#6a4ce2", "#ee7fac", "#c4c4c4"]
    data["profile_L"] = {"stages": stages, **prof}
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, v in enumerate(prof):
        left = 0
        for j, (s, t, c) in enumerate(zip(stages, prof[v], scol)):
            if t:
                ax.barh(i, t, left=left, color=c, edgecolor="white", linewidth=2, height=0.6,
                        hatch="//" if j == len(stages) - 1 else None, label=s)
                left += t
        ax.text(left + 0.6, i, f"{left:.1f} ms", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(prof)), [LABEL[v] for v in prof], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("one call at L (ms): profiled GPU time per stage + idle up to the harness device time", color=INK,
                  fontsize=9)
    style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(s) for s in stages if s in lab]
    ax.legend([h[i] for i in order], [lab[i] for i in order], frameon=False, fontsize=8, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.3))
    ax.set_xlim(0, 75)
    fig.tight_layout()
    fig.savefig(OUT / "vloc_breakdown_L.png", dpi=160)
    plt.close(fig)

    # ---- plot 5: ngrid sweep (dev loop, m = 64): smooth vs prime grid edges
    swf = LOGS / "sweep.jsonl"
    sw = [json.loads(line) for line in swf.read_text().splitlines()] if swf.exists() else []
    primes = {29, 31, 37, 43, 53, 59}
    opt = sorted((r for r in sw if r["variant"] == "v5_lean"), key=lambda r: r["ngrid"])
    import math
    data["sweep"] = [dict(ngrid=r["ngrid"], v=r["variant"], ms=r["median_ms"]) for r in sw]
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
    for v in ["v0_baseline", "v5_lean"]:
        rr = sorted((r for r in sw if r["variant"] == v), key=lambda r: r["ngrid"])
        axs[0].plot([r["ngrid"] for r in rr], [r["median_ms"] for r in rr], marker="o", lw=2, ms=6, color=COL[v],
                    label=LABEL[v], markeredgecolor="white", markeredgewidth=1.5)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("grid edge ngrid (m = 64 bands)", color=INK, fontsize=9)
    axs[0].set_ylabel("ms per call (log)", color=INK, fontsize=9)
    axs[0].legend(frameon=False, fontsize=9)
    style(axs[0])
    ns = [1e6 * r["median_ms"] / (64 * 2 * r["ngrid"] ** 3 * math.log2(r["ngrid"] ** 3)) for r in opt]
    cols = ["#f47230" if r["ngrid"] in primes else "#257de0" for r in opt]
    axs[1].bar([str(r["ngrid"]) for r in opt], ns, color=cols, edgecolor="white", linewidth=2)
    axs[1].set_xlabel("grid edge ngrid (orange = prime)", color=INK, fontsize=9)
    axs[1].set_ylabel("v5 ns per (point · log2 nnr · FFT)", color=INK, fontsize=9)
    style(axs[1])
    fig.tight_layout()
    fig.savefig(OUT / "vloc_sweep.png", dpi=160)
    plt.close(fig)

    # fp32 side experiment (dev loop)
    fp = [json.loads(line) for line in (LOGS / "fp32.jsonl").read_text().splitlines()] if (LOGS / "fp32.jsonl").exists() else []
    data["fp32"] = [dict(ngrid=r["ngrid"], m=r["m"], v=r["variant"], ms=r["median_ms"]) for r in fp]

    md += ["", "## Plots", "", "![times](vloc_times.png)", "![speedup](vloc_speedup.png)", "![tried](vloc_tried.png)",
           "![breakdown](vloc_breakdown_L.png)", "![sweep](vloc_sweep.png)", "",
           "All rows (every session, including the superseded v4/v5 chunk rule): `vloc_all_rows.csv`."]
    (OUT / "README.md").write_text("\n".join(md) + "\n")
    (OUT / "vloc_all_rows.csv").write_text("\n".join(csv) + "\n")
    (OUT / "data.json").write_text(json.dumps(data, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
