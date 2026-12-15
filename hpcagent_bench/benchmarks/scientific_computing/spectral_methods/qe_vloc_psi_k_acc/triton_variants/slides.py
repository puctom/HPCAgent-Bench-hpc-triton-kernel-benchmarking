"""Slide figures (16:9, team colours, one takeaway per figure) for vloc_psi_k_acc and the other QE kernels of the
spectral_methods dwarf (vexx_k, cegterg). Run on the login node from the repo root after the jobs:

    uv run python <this folder>/slides.py [--out <this folder>/figures/slides]

Sources, named again in every footer:
  * times: the harness (profiling/canon.db: validated run-framework runs, median of 20 calls, 95% CI from
    team_plots/stats.py; fp32 in profiling/canon_fp32.db), never a profiler;
  * GPU busy time per kernel class: Nsight Systems through the harness's own call path (harness_call.py), median
    profiled call; idle = harness median - busy (nsys's own tracing slows the host side, so its wall times are not used);
  * bytes, hit rates, pipe use, stalls: Nsight Compute through the same path (one timed call, "call 1").
"""

import argparse
import collections
import csv
import json
import math
import pathlib
import sqlite3
import statistics
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

VDIR = pathlib.Path(__file__).resolve().parent
REPO = VDIR.parents[5]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(VDIR))
import slide_style as ss  # noqa: E402
from team_plots import stats, style  # noqa: E402

SM = REPO / "hpcagent_bench/benchmarks/scientific_computing/spectral_methods"
CANON = REPO / "profiling/canon.db"
CANON32 = REPO / "profiling/canon_fp32.db"
PRESETS = ["S", "M", "L", "XL"]
B, O, A, Y, MG, G, VI, R = style.SERIES
GREY = "#c9c9c9"
IDLE = "GPU idle (waiting for the host)"


# ------------------------------------------------------------------ data
def canon(kernel, db=CANON):
    """{(run, preset): (median, lo, hi)} of the latest validated row per run / preset."""
    out = {}
    if not db.exists():
        return out
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    for run, preset, reps in con.execute(
            "SELECT run, preset, reps_ms FROM canon WHERE kernel=? AND validated=1 ORDER BY ts_ms", (kernel,)):
        r = json.loads(reps)
        out[(run.removeprefix("triton-"), preset)] = (stats.median(r), *stats.median_ci(r))
    return out


def nsys_calls(path, classify):
    """Per timed call (NVTX 'call i', i >= 1): GPU busy (union of kernel intervals), time per class, kernel count,
    kernels as (start, end, class) relative to the call start."""
    if not path.exists():
        return []
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    calls = []
    rng = c.execute("SELECT start, end, coalesce(text, (SELECT value FROM StringIds WHERE id = textId)) "
                    "FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start").fetchall()
    for s, e, t in rng:
        if not str(t).startswith("call") or str(t) == "call 0":
            continue
        ks = c.execute("SELECT k.start, k.end, d.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds d "
                       "ON d.id = k.demangledName WHERE k.start >= ? AND k.end <= ? ORDER BY k.start", (s, e)).fetchall()
        busy, last, per = 0, s, collections.Counter()
        for a, b, n in ks:
            per[classify(n)] += (b - a) * 1e-6
            a2 = max(a, last)
            if b > a2:
                busy += b - a2
                last = max(last, b)
        calls.append(dict(busy=busy * 1e-6, per=per, n=len(ks),
                          kernels=[((a - s) * 1e-6, (b - s) * 1e-6, classify(n)) for a, b, n in ks]))
    return calls


def median_call(calls):
    return sorted(calls, key=lambda x: x["busy"])[len(calls) // 2] if calls else None


def ncu_rows(path, classify):
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text(errors="replace").splitlines() if ln.startswith('"')]
    if len(lines) < 3:
        return []
    head, units, *data = list(csv.reader(lines))
    out = []
    for d in data:
        r = dict(zip(head, d))
        r["_u"] = dict(zip(head, units))
        r["class"] = classify(r["Kernel Name"])
        out.append(r)
    return out


SCALE = {"": 1, "ns": 1e-9, "us": 1e-6, "ms": 1e-3, "byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "nsecond": 1e-9, "usecond": 1e-6,
         "msecond": 1e-3, "second": 1, "%": 1, "inst": 1, "Kinst": 1e3, "Minst": 1e6, "Ginst": 1e9, "sector": 1,
         "Ksector": 1e3, "Msector": 1e6, "Gsector": 1e9, "cycle": 1}


def val(r, m):
    s = r.get(m, "").replace(",", "").strip()
    if s in ("", "n/a"):
        return float("nan")
    return float(s) * SCALE.get(r["_u"].get(m, "").strip(), 1)


# ------------------------------------------------------------------ kernel classes
def vloc_class(n):
    n = n.lower()
    if "fft" in n:
        return "cuFFT"
    if "fillfunctor" in n:
        return "zero-fill"
    if n.startswith("scatter_kernel"):
        return "scatter"
    if n.startswith("multiply_kernel"):
        return "V multiply"
    if n.startswith("accumulate_kernel"):
        return "gather-accumulate"
    return "torch copies / scaling"


VLOC_CLASSES = ["cuFFT", "torch copies / scaling", "zero-fill", "scatter", "V multiply", "gather-accumulate"]
VLOC_COL = dict(zip(VLOC_CLASSES, [B, O, Y, A, G, VI]))


def vexx_class(n):
    n = n.lower()
    if "fft" in n:
        return "cuFFT"
    if n.startswith("pair_density"):
        return "pair density"
    if n.startswith("coulomb"):
        return "Coulomb multiply"
    if n.startswith("accumulate"):
        return "accumulate"
    return "other (scatter, gather, torch)"


VEXX_CLASSES = ["cuFFT", "pair density", "Coulomb multiply", "accumulate", "other (scatter, gather, torch)"]
VEXX_COL = dict(zip(VEXX_CLASSES, [B, A, G, VI, O]))


def cg_class(n):
    n = n.lower()
    if "fft" in n:
        return "cuFFT"
    if "cutlass" in n or "gemm" in n or "gemv" in n:
        return "cuBLAS GEMM"
    if any(k in n for k in ("sytrd", "steqr", "laed", "ormtr", "ormqr", "getrf", "trsm", "potrf", "syevd",
                            "lansy", "orgtr", "larf", "geqrf", "trtri", "getrs", "potrs", "cusolver", "dsyev",
                            "zheev", "stedc", "batch_", "laswp", "trmm", "herk", "lacpy", "kernel_lacpy")):
        return "cuSOLVER (eigh, Cholesky, inv, solve)"
    if any(k in n for k in ("scatter", "potential", "kinetic", "gather", "residual", "g_psi", "norm_kernel",
                            "scale_kernel", "correction")):
        return "Triton grid / vector kernels"
    return "torch small ops (copy, index, where, ...)"


CG_CLASSES = ["cuSOLVER (eigh, Cholesky, inv, solve)", "cuBLAS GEMM", "cuFFT", "Triton grid / vector kernels",
              "torch small ops (copy, index, where, ...)"]
CG_COL = dict(zip(CG_CLASSES, [R, MG, B, A, O]))


# ------------------------------------------------------------------ figures
def fmt(t):
    return f"{t:.3g}" if t < 100 else f"{t:.0f}"


def speedup_fig(out, kernel, runs, names, title, subtitle, footer, presets=PRESETS, db=CANON, base="v0",
                ylim=None):
    """Grouped bars: speedup over the baseline per preset, absolute median on every bar."""
    ct = canon(kernel, db)
    pres = [p for p in presets if (base, p) in ct]
    vers = [v for v in runs if any((v, p) in ct for p in pres)]
    fig, ax = ss.figure(bottom=0.2)
    w = 0.8 / len(pres)
    x = np.arange(len(vers))
    top = 1
    for i, p in enumerate(pres):
        b0 = ct[(base, p)]
        for j, v in enumerate(vers):
            if (v, p) not in ct:
                continue
            t = ct[(v, p)]
            sp = b0[0] / t[0]
            lo, hi = b0[1] / t[2], b0[2] / t[1]
            top = max(top, hi)
            xx = x[j] + (i - (len(pres) - 1) / 2) * w
            ax.bar(xx, sp, w * 0.92, color=style.PRESET[p], label=f"{p}  (v0 {fmt(b0[0])} ms)" if j == 0 else None)
            ax.plot([xx, xx], [lo, hi], color=ss.INK, lw=1.2)
            ms = fmt(t[0])
            ax.text(xx, hi * 1.04, ms, ha="center", va="bottom", fontsize=10.5, color=ss.INK2, rotation=90)
    ax.axhline(1, color=ss.INK2, lw=1)
    ax.set_yscale("log", base=2)
    yt = [t for t in (0.5, 1, 2, 4, 8, 16, 32) if t <= top * 3]
    ax.set_yticks(yt, [f"{t:g}×" for t in yt])
    ax.set_ylim(ylim or (0.7, top * 3.2))
    ax.set_xticks(x, [names.get(v, v) for v in vers])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=len(pres), bbox_to_anchor=(0, 1.02))
    ss.finish(fig, out, title, subtitle, footer)


def fig_fft_sizes(out):
    p = REPO / "results/fft_sizes_fp64.json"
    if not p.exists():
        return
    rows = json.loads(p.read_text())["rows"]
    fig, ax = ss.figure(bottom=0.2, right=0.79)
    cat = [(5, "≤ 5 (QE's choice)", B), (7, "7", A), (13, "11 or 13", Y), (10**9, "≥ 17", R)]
    lo = 0
    for hi, lab, col in cat:
        xs = [r["n"] for r in rows if lo < r["largest_prime"] <= hi]
        ys = [r["ns_per_point"] for r in rows if lo < r["largest_prime"] <= hi]
        ax.scatter(xs, ys, s=46, color=col, label=lab, zorder=3, edgecolor="white", linewidth=0.8)
        lo = hi
    ax.axvspan(27, 60, color="#f2f2f2", zorder=0)
    ax.text(37, 4.3, "vloc fuzzed\n(ngrid 27 … 60)", ha="center",
            va="top", fontsize=13, color=ss.INK2)
    ax.axvspan(48, 78, color="#e8f1fc", zorder=0, alpha=0.6)
    ax.text(70, 4.3, "vexx_k fuzzed\n(ngrid 48 … 78)", ha="center", va="top", fontsize=13, color=ss.INK2)
    marks = {27: "vloc M", 60: "vloc L", 132: "vloc XL", 48: "vexx M", 78: "vexx L", 80: "vexx XL"}
    offs = {27: (0, 30), 60: (0, 34), 132: (0, 30), 48: (-10, 55), 78: (0, 40), 80: (30, 50)}
    by_n = {r["n"]: r for r in rows}
    for n, lab in marks.items():
        if n in by_n:
            ax.annotate(f"{lab}\n{n} = {factor(n)}", (n, by_n[n]["ns_per_point"]), xytext=offs[n],
                        textcoords="offset points", ha="center", fontsize=11.5, color=ss.INK,
                        arrowprops=dict(arrowstyle="-", color=ss.INK2, lw=0.8))
    if 131 in by_n:
        ax.annotate("primes 131, 137, 139", (131, by_n[131]["ns_per_point"]), xytext=(-12, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=12)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks([0.3, 0.5, 1, 2, 4], ["0.3", "0.5", "1", "2", "4"])
    ax.set_xlabel("cubic grid edge n (grid of n³ points)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=13, title="largest prime factor of n",
              title_fontsize=13)
    ss.finish(fig, out, "Grid size matters: up to 4× per point (10× for primes)",
              "Time per grid point [ns] of a batched complex fp64 3-D FFT (torch.fft.fftn = cuFFT), log scale",
              "Library microbenchmark (fft_sizes.py): ~128 MiB batch per size, median of 10 calls after 3 warm-up. "
              "cuFFT docs: sizes 2^a 3^b 5^c 7^d are optimized, smaller primes are faster\n"
              "(docs.nvidia.com/cuda/archive/12.6.0/cufft/index.html). QE's good_fft_order (FFTXlib) rounds FFT "
              "grids up to 2^a 3^b 5^c when FFTW-like libraries are used.")


def factor(n):
    f, p = [], 2
    while n > 1:
        k = 0
        while n % p == 0:
            n //= p
            k += 1
        if k:
            f.append(f"{p}" + (f"^{k}" if k > 1 else ""))
        p += 1
    return "·".join(f).replace("^2", "²").replace("^3", "³").replace("^4", "⁴").replace("^5", "⁵").replace("^7", "⁷")


def fig_fp32(out):
    c64, c32 = canon("qe_vloc_psi_k_acc"), canon("qe_vloc_psi_k_acc", CANON32)
    vers = ["v0", "v1", "v3", "v4", "v5"]
    fig, axs = plt.subplots(1, 2, figsize=(13.33, 7.5))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.17, wspace=0.18)
    for ax, p in zip(axs, ("L", "XL")):
        x = np.arange(len(vers))
        for k, (ct, lab, col) in enumerate(((c64, "fp64 (graded)", B), (c32, "fp32 (side experiment)", O))):
            ys = [ct.get((v, p), (np.nan,))[0] for v in vers]
            ax.bar(x + (k - 0.5) * 0.38, ys, 0.36, color=col, label=lab)
            for xi, yv in zip(x, ys):
                if not np.isnan(yv):
                    ax.text(xi + (k - 0.5) * 0.38, yv * 1.04, f"{yv:.3g}", ha="center", va="bottom", fontsize=11)
        ax.set_xticks(x, vers)
        ax.set_yscale("log")
        ax.set_title(f"{p}", loc="left", fontsize=19, fontweight="bold")
        ax.grid(axis="x", visible=False)
        if p == "L":
            ax.legend(loc="upper right")
    ss.finish(fig, out, "fp32: FFT turns memory-bound, L2 chunks win",
              "vloc_psi_k_acc, median time per call [ms], log scale: fp64 vs fp32 for every version",
              "Harness medians of 20 validated calls (canon.db / canon_fp32.db). fp32 is allowed by the kernel's "
              "manifest (allowed_precisions defaults to fp64 + fp32); graded numbers are fp64.\n"
              "At XL one fp32 band (18 MB) fits the 32 MiB L2, one fp64 band (37 MB) does not: v1/v3's big batches "
              "are SLOWER than v0's band-at-a-time in fp32.")


def time_split_fig(out, title, subtitle, footer, rows, classes, colors, xmax=None, unit="ms"):
    """rows: [(label, harness_ms, {class: busy ms}, n_kernels)]. Bar = harness median; classes + idle."""
    fig, ax = ss.figure(left=0.17, bottom=0.27, right=0.97)
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for k in classes + [IDLE]:
        if k == IDLE:
            w = np.array([max(t - sum(per.values()), 0) for _, t, per, _ in rows])
            kw = dict(color="white", edgecolor=ss.INK2, hatch="///", linewidth=0.8)
        else:
            w = np.array([per.get(k, 0.0) for _, _, per, _ in rows])
            kw = dict(color=colors[k], edgecolor="white", linewidth=1)
        if not w.any():
            continue
        ax.barh(y, w, 0.62, left=left, label=k, **kw)
        left += w
    for yi, (_, t, per, nk) in zip(y, rows):
        busy = sum(per.values())
        ax.text(t, yi, f"  {fmt(t)} {unit}   ({100 * busy / t:.0f}% busy, {nk} kernels)", va="center", ha="left",
                fontsize=13, color=ss.INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, xmax or max(r[1] for r in rows) * 1.45)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(-0.16, -0.09), ncol=3, fontsize=13)
    ss.finish(fig, out, title, subtitle, footer)


def split_rows(kernel, prof, vers, names, preset, classify):
    ct = canon(kernel)
    rows = []
    for v in vers:
        c = median_call(nsys_calls(REPO / f"results/{prof}/nsys_{v}_{preset}_fp64.sqlite", classify))
        run = v.split("_")[0]
        if c is None or (run, preset) not in ct:
            continue
        busy = c["busy"]
        tot = sum(c["per"].values()) or 1
        per = {k: x * busy / tot for k, x in c["per"].items()}  # classes scaled to the busy union (tiny overlaps)
        rows.append((names[v], ct[(run, preset)][0], per, c["n"]))
    return rows


NSYS_FOOT = ("Bar length: harness median (canon.db, 20 validated calls). Colours: GPU kernel time of the median "
             "profiled call, Nsight Systems through the harness's call path (harness_call.py);\nhatched: the rest of the "
             "call, when the GPU has nothing to run because the Python host is still issuing the next launch / sync.")


def fig_vloc_splits(out):
    names = {"v0_baseline": "v0  per band", "v5_lean": "v5  batched,\nL2 chunks", "v7_cupyplan": "v7  v5 + CuPy\nplans"}
    for p, title in (("M", "M: the plain port's GPU is idle 92% of the call"),
                     ("L", "L: batching removes the idle third; ~90% cuFFT")):
        rows = split_rows("qe_vloc_psi_k_acc", "vloc_prof", list(names), names, p, vloc_class)
        if rows:
            time_split_fig(out / f"vloc_split_{p}", title,
                           f"vloc_psi_k_acc, {p}, fp64: where one call's time goes [ms]", NSYS_FOOT, rows,
                           VLOC_CLASSES, VLOC_COL)


def fig_vexx_split(out):
    names = {"v0_baseline": "v0  per pair", "v3_bandblock": "v3  B×J pairs\nper launch"}
    for p in ("S", "M"):
        rows = split_rows("qe_vexx_k", "qe_vexx_k_prof", list(names), names, p, vexx_class)
        if rows:
            time_split_fig(out / f"vexx_split_{p}",
                           "vexx_k M: from 80% idle to FFT-bound" if p == "M" else
                           "vexx_k S: 0.2 ms of GPU work in a 12 ms call",
                           f"vexx_k (exact exchange), {p}, fp64: where one call's time goes [ms]", NSYS_FOOT, rows,
                           VEXX_CLASSES, VEXX_COL)


def fig_cg_split(out):
    names = {"v0_baseline": "v0  eigh on GPU", "v1_host": "v1  eigh on host", "v2_fused": "v2  + fused",
             "v3_lean": "v3  + lean host"}
    for p in ("S", "XL"):
        rows = split_rows("qe_cegterg", "qe_cegterg_prof", list(names), names, p, cg_class)
        if rows:
            time_split_fig(out / f"cegterg_split_{p}",
                           "cegterg: latency-bound (solver + syncs), not FFT-bound",
                           f"cegterg (block Davidson), {p}, fp64: where one call's time goes [ms]", NSYS_FOOT, rows,
                           CG_CLASSES, CG_COL)


def fig_timeline(out, preset="M"):
    data = []
    names = {"v0_baseline": "v0", "v5_lean": "v5"}
    ct = canon("qe_vloc_psi_k_acc")
    for v in names:
        c = median_call(nsys_calls(REPO / f"results/vloc_prof/nsys_{v}_{preset}_fp64.sqlite", vloc_class))
        if c:
            data.append((v, c))
    if len(data) < 2:
        return
    fig, axs = plt.subplots(2, 1, figsize=(13.33, 7.5), sharex=False)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.72, bottom=0.17, hspace=0.75)
    for ax, (v, c) in zip(axs, data):
        end = max(b for _, b, _ in c["kernels"])
        for a, b, k in c["kernels"]:
            ax.barh(0, max(b - a, end * 0.0008), left=a, height=0.8, color=VLOC_COL[k], linewidth=0)
        ax.set_yticks([])
        ax.set_xlim(0, end * 1.01)
        ax.grid(axis="y", visible=False)
        t = ct.get((v.split("_")[0], preset), (float("nan"),))[0]
        ax.set_title(f"{names[v]}: {c['n']} kernels, GPU busy {c['busy']:.2f} ms of a {t:.3g} ms call "
                     f"({100 * c['busy'] / t:.0f}%; harness median)", loc="left", fontsize=16)
        ax.set_xlabel("time since the call started [ms] (profiled call; the host side runs slower under the tracer)",
                      fontsize=13)
    fig.legend(handles=[Patch(color=VLOC_COL[k], label=k) for k in VLOC_CLASSES], ncol=6, fontsize=12,
               loc="upper left", bbox_to_anchor=(0.05, 0.85))
    ss.finish(fig, out / f"vloc_timeline_{preset}",
              "Waiting on the host: short kernels, long gaps",
              f"vloc_psi_k_acc, {preset}, fp64: every GPU kernel of one call on a time axis (Nsight Systems)",
              "The gaps are the time Python + PyTorch + Triton + the CUDA driver need to issue the next launch "
              "(~20-50 µs each); a kernel of a 27³ grid runs for 2-10 µs.")


def fig_dwarf(out):
    """Baseline vs best, every QE kernel and preset, log scale."""
    ks = [("qe_vloc_psi_k_acc", "vloc_psi_k_acc\n(local potential)", "v5"),
          ("qe_vexx_k", "vexx_k\n(exact exchange)", "v3"), ("qe_cegterg", "cegterg\n(Davidson)", "v2")]
    fig, ax = ss.figure(bottom=0.25)
    xs, labs = [], []
    x = 0
    for k, name, best in ks:
        ct = canon(k)
        for p in PRESETS:
            if ("v0", p) not in ct or (best, p) not in ct:
                continue
            t0, t1 = ct[("v0", p)][0], ct[(best, p)][0]
            ax.bar(x - 0.2, t0, 0.38, color=GREY, label="plain Triton port (v0)" if not xs else None)
            ax.bar(x + 0.2, t1, 0.38, color=B, label="optimized (best version)" if not xs else None)
            ax.text(x + 0.2, t1 * 1.1, f"{t0 / t1:.1f}×", ha="center", va="bottom", fontsize=13, fontweight="bold")
            xs.append(x)
            labs.append(p)
            x += 1
        ax.text(np.mean(xs[-4:]), -0.075, name, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=15, color=ss.INK, fontweight="bold")
        x += 0.8
    ax.set_xticks(xs, labs)
    ax.set_yscale("log")
    ax.set_ylabel("median time per call [ms]")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ss.finish(fig, out / "dwarf_summary", "Three QE kernels, one recipe: batch, cut host work",
              "Median time per call [ms], log scale, plain port vs best version, every preset (fp64, all validated)",
              "Harness medians of 20 validated calls (canon.db). Best: vloc v5, vexx_k v3, cegterg v2.")


# ------------------------------------------------------------------ Nsight Compute figures (vloc, L)
VP = REPO / "results/vloc_prof"
NCU_FOOT = ("Nsight Compute through the harness's call path (harness_call.py, the second timed call); duration-weighted "
            "means over each class's kernels. ncu replays every kernel at base clock: use it for ratios, not times.")


def wmean(xs, m):
    w = [val(x, "gpu__time_duration.sum") for x in xs]
    v = [val(x, m) for x in xs]
    ok = [(a, b) for a, b in zip(w, v) if not math.isnan(b)]
    return sum(a * b for a, b in ok) / max(sum(a for a, _ in ok), 1e-30) if ok else float("nan")


def groups(rows):
    g = collections.defaultdict(list)
    for x in rows:
        g[x["class"]].append(x)
    return g


def fig_pipes(out, v="v5_lean", preset="L"):
    r = ncu_rows(VP / f"ncu_counts_{v}_{preset}_fp64.csv", vloc_class)
    if not r:
        return
    g = groups(r)
    ks = [k for k in VLOC_CLASSES if k in g]
    tot = sum(val(x, "gpu__time_duration.sum") for x in r)
    mets = [("sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active", "FP64 pipe busy", B),
            ("dram__throughput.avg.pct_of_peak_sustained_elapsed", "DRAM bandwidth", O),
            ("smsp__issue_active.avg.pct_of_peak_sustained_active", "instruction issue", A)]
    fig, ax = ss.figure(bottom=0.22)
    x = np.arange(len(ks))
    w = 0.26
    for j, (m, lab, col) in enumerate(mets):
        vals = [wmean(g[k], m) for k in ks]
        ax.bar(x + (j - 1) * w, vals, w * 0.92, color=col, label=lab)
        for xi, vv in zip(x + (j - 1) * w, vals):
            ax.text(xi, vv + 1.2, f"{vv:.0f}", ha="center", va="bottom", fontsize=13)
    share = {k: 100 * sum(val(y, "gpu__time_duration.sum") for y in g[k]) / tot for k in ks}
    ax.set_xticks(x, [f"{k}\n{share[k]:.1f}% of GPU time" for k in ks])
    ax.set_ylim(0, 108)
    ax.axhline(100, color=ss.AXIS, lw=1)
    ax.set_ylabel("% of peak (while the kernel runs)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=3)
    ss.finish(fig, out / f"vloc_pipes_{preset}", "cuFFT is FP64-bound, our kernels are memory-bound",
              f"vloc_psi_k_acc {v.split('_')[0]}, {preset}, fp64: busy share of the FP64 unit, DRAM bandwidth and "
              "instruction issue per kernel class", NCU_FOOT)


STALLS = [("tex_throttle", "FP64 queue full (TEX throttle)", B),
          ("short_scoreboard", "waiting for an FP64 / shared-mem result", A),
          ("barrier", "barrier (block-wide sync)", VI),
          ("long_scoreboard", "waiting for memory (L2 / DRAM)", R),
          ("mio_throttle", "shared-mem / MIO queue full", MG),
          ("lg_throttle", "load/store queue full", O),
          ("drain", "draining stores at exit", Y)]


def fig_stalls(out, vers=("v0_baseline", "v5_lean"), preset="L"):
    """Stall shares: rows = (version, class) for cuFFT and our memory kernels."""
    pre = "smsp__pcsamp_warps_issue_stalled_"
    rows = []
    for v in vers:
        r = ncu_rows(VP / f"ncu_full_{v}_{preset}_fp64.csv", vloc_class)
        if not r:
            continue
        allst = [m for m in r[0] if m.startswith(pre) and not m.endswith("_not_issued")]
        g = groups(r)
        for k in ("cuFFT", "V multiply", "gather-accumulate", "scatter"):
            if k not in g:
                continue
            tot = sum(val(x, m) for x in g[k] for m in allst)
            if tot <= 0:
                continue
            sh = [sum(val(x, pre + key) for x in g[k]) / tot * 100 for key, _, _ in STALLS]
            rows.append((f"{v.split('_')[0]}  {k}", sh + [100 - sum(sh)]))
    if not rows:
        return
    fig, ax = ss.figure(left=0.24, bottom=0.33, right=0.97)
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for j, (key, lab, col) in enumerate(STALLS + [(None, "other (incl. issuing)", GREY)]):
        sh = np.array([r[1][j] for r in rows])
        ax.barh(y, sh, 0.7, left=left, color=col, label=lab, edgecolor="white", linewidth=1)
        for yi, l0, v_ in zip(y, left, sh):
            if v_ >= 8:
                ax.text(l0 + v_ / 2, yi, f"{v_:.0f}%", ha="center", va="center", fontsize=12,
                        color=ss.INK if col in (Y, GREY, A) else "white")
        left += sh
    ax.set_yticks(y, [r[0] for r in rows], fontsize=13)
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("share of a warp's stalled cycles [%]")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.3, -0.13), ncol=3, fontsize=12.5)
    ss.finish(fig, out / f"vloc_stalls_{preset}", "Why warps wait: cuFFT on the FP64 unit, ours on memory",
              f"vloc_psi_k_acc, {preset}, fp64: stall reasons per kernel class and version (Nsight Compute PC sampling)",
              "Nsight Compute --set full on the first 40 kernels of the second timed call (harness path). On GeForce, "
              "FP64 instructions go through a narrow queue: a full one shows as TEX throttle.")


def fig_l2(out, vers=("v3_nonorm", "v5_lean"), preset="L"):
    """What L2 chunking changes, per kernel class: DRAM reads, DRAM writes, kernel time (ncu)."""
    data = []
    for v in vers:
        r = ncu_rows(VP / f"ncu_counts_{v}_{preset}_fp64.csv", vloc_class)
        if r:
            data.append((v, groups(r)))
    if len(data) < 2:
        return
    ks = ["cuFFT", "zero-fill", "scatter", "V multiply", "gather-accumulate"]
    fig, axs = plt.subplots(1, 3, figsize=(13.33, 7.5))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.76, bottom=0.25, wspace=0.28)
    cols = [GREY, B]
    labs = {"v3_nonorm": "v3: whole batch", "v4_l2chunk": "v4: 16 MB chunks", "v5_lean": "v5: 16 MB chunks"}
    x = np.arange(len(ks))
    w = 0.38
    mets = [("dram__bytes_op_read.sum", 1e-9, "DRAM reads [GB]"), ("dram__bytes_op_write.sum", 1e-9, "DRAM writes [GB]"),
            ("gpu__time_duration.sum", 1e3, "kernel time [ms] (ncu)")]
    for ax, (m, sc, title) in zip(axs, mets):
        top = 0
        for j, (v, g) in enumerate(data):
            ys = [sum(val(y, m) for y in g.get(k, [])) * sc for k in ks]
            top = max(top, max(ys))
            xx = x + (j - 0.5) * w
            ax.bar(xx, ys, w * 0.92, color=cols[j], label=labs[v])
            for a_, b_ in zip(xx, ys):
                ax.text(a_, b_ + 0.01 * top + 0.005, f"{b_:.2f}" if b_ < 10 else f"{b_:.1f}", ha="center",
                        va="bottom", fontsize=10, rotation=90)
        ax.set_ylim(0, top * 1.25)
        ax.set_xticks(x, ["cuFFT", "zero-\nfill", "scatter", "V\nmultiply", "gather-\nacc."], fontsize=12.5)
        ax.set_title(title, loc="left", fontsize=16)
        ax.grid(axis="x", visible=False)
    axs[0].legend(loc="upper right", fontsize=13)
    tot = [sum(val(y, "dram__bytes_op_read.sum") + val(y, "dram__bytes_op_write.sum") for k in ks for y in g.get(k, []))
           / 1e9 for _, g in data]
    ss.finish(fig, out / f"vloc_l2_{preset}", "L2 chunks save DRAM writes, not reads",
              f"vloc_psi_k_acc, {preset}, fp64, per kernel class: DRAM traffic {tot[0]:.2f} → {tot[1]:.2f} GB per call; "
              "harness time −5%",
              NCU_FOOT + " Writes vanish because a chunk's dirty lines are overwritten / consumed in L2 before they are "
              "evicted; every cuFFT pass still reads its input from DRAM, and the smaller FFT calls run ~5% longer.")

def fig_lxl(out):
    """Main storyline figure: L and XL only, plain port vs best, fp64 (graded) and fp32 (allowed side experiment)."""
    ks = [("qe_vloc_psi_k_acc", "vloc_psi_k_acc", "v5", "v4"), ("qe_vexx_k", "vexx_k", "v3", "v3"),
          ("qe_cegterg", "cegterg", "v2", None)]
    fig, ax = ss.figure(bottom=0.25)
    x, xs, labs = 0.0, [], []
    series = [("fp64: plain port v0", GREY, CANON, "v0"), ("fp64: best", B, CANON, None),
              ("fp32: plain port v0", "#f9c9a8", CANON32, "v0"), ("fp32: best", O, CANON32, None)]
    seen = set()
    for k, name, b64, b32 in ks:
        c64, c32 = canon(k), canon(k, CANON32)
        start = x
        for p in ("L", "XL"):
            vals = []
            for lab, col, db, run in series:
                ct = c64 if db is CANON else c32
                r = run or (b64 if db is CANON else b32)
                if r is None or (r, p) not in ct:
                    vals.append(None)
                    continue
                vals.append((lab, col, ct[(r, p)][0]))
            w = 0.2
            for j, v in enumerate(vals):
                if v is None:
                    continue
                lab, col, t = v
                ax.bar(x + (j - 1.5) * w, t, w * 0.92, color=col, label=lab if lab not in seen else None)
                seen.add(lab)
            for j0, j1 in ((0, 1), (2, 3)):
                if vals[j0] and vals[j1]:
                    sp = vals[j0][2] / vals[j1][2]
                    ax.text(x + (j1 - 1.5) * w, vals[j1][2] * 1.12, f"{sp:.2g}×", ha="center", va="bottom",
                            fontsize=12, fontweight="bold")
            xs.append(x)
            labs.append(p)
            x += 1
        ax.text((start + x - 1) / 2, -0.075, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=15, fontweight="bold")
        x += 0.6
    ax.set_xticks(xs, labs)
    ax.set_yscale("log")
    ax.set_ylabel("median time per call [ms]")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, fontsize=13)
    ss.finish(fig, out / "lxl_summary", "At L/XL: 1.1–2.4× in fp64, up to 9× in fp32",
              "Median time per call [ms], log scale, L and XL; label = speedup of the best version over the plain port",
              "Harness medians of 20 validated calls: fp64 = the graded precision (canon.db), fp32 = allowed side experiment "
              "(canon_fp32.db; cegterg allows fp64 only). Best: vloc v5 (fp64) / v4 (fp32), vexx_k v3, cegterg v2.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=VDIR / "figures/slides")
    a = ap.parse_args()
    ss.use()
    out = a.out
    vn = {"v1": "v1\nbatched", "v3": "v3\nno scale pass", "v4": "v4\nL2 chunks", "v5": "v5\nlean host",
          "v6": "v6\nCuPy FFT", "v7": "v7\nCuPy plans"}
    speedup_fig(out / "vloc_speedup", "qe_vloc_psi_k_acc", ["v1", "v3", "v4", "v5", "v6", "v7"], vn,
                "vloc: 15.6× at M, 1.9× at L (cuFFT floor)",
                "Speedup over the plain Triton port v0 (log scale), per preset; number on bar = median ms per call",
                "Harness: run-framework, fp64, validated, median of 20 calls, whiskers = 95% CI of the speedup "
                "(team_plots/stats.py). v6/v7 follow the repo's CuPy library rule.")
    speedup_fig(out / "vexx_speedup", "qe_vexx_k", ["v1", "v2", "v3"],
                {"v1": "v1\npartners batched", "v2": "v2\nno scale pass", "v3": "v3\nband blocks"},
                "vexx_k: 4.8× at M, ~1.1× at L/XL (cuFFT floor)",
                "Speedup over the plain Triton port v0 (log scale), per preset; number on bar = median ms per call",
                "Harness: run-framework, fp64, validated, median of 20 calls, whiskers = 95% CI.")
    speedup_fig(out / "cegterg_speedup", "qe_cegterg", ["v1", "v2", "v3"],
                {"v1": "v1\nsmall matrices on host", "v2": "v2\n+ fused kernels", "v3": "v3\n+ fewer host ops"},
                "cegterg: 1.8–2.5× (eigenproblem on host, fused kernels)",
                "Speedup over the plain Triton port v0 (log scale), per preset; number on bar = median ms per call",
                "Harness: run-framework, fp64 (the only precision cegterg allows), validated, median of 20 calls, "
                "whiskers = 95% CI.")
    fig_fft_sizes(out / "fft_sizes")
    fig_fp32(out / "vloc_fp32")
    fig_vloc_splits(out)
    fig_timeline(out, "M")
    fig_vexx_split(out)
    fig_cg_split(out)
    fig_dwarf(out)
    fig_lxl(out)
    fig_pipes(out)
    fig_stalls(out)
    fig_l2(out)


if __name__ == "__main__":
    main()
