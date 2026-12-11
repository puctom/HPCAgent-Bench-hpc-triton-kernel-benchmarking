"""Nsight figures of the vloc variants in the team style (team_plots/style.py): where the time goes, host gaps,
DRAM traffic, instructions, pipe use and stall reasons. Run on the login node, from the repo root, after
profile.sh:

    uv run python <this folder>/plots.py [--prof results/vloc_prof] [--out <this folder>/figures]

Sources (every figure names its own in the .md table next to it):
  * times of a call: the harness (profiling/canon.db, validated triton-<version> runs, median of 20; fp32 from
    profiling/canon_fp32.db), never a profiler;
  * GPU busy time and kernel classes: Nsight Systems through the harness's call path (harness_call.py: the same
    inputs, input copies, warm-up and CUDA-event bracket as run-framework), median of the timed calls;
  * bytes, instructions, flops, pipe use: Nsight Compute counters, every kernel of one call (ncu_counts_*);
  * stall reasons: Nsight Compute --set full on the first FULL_LAUNCHES kernels of one call (ncu_full_*), weighted
    by kernel duration (every band / chunk runs the same kernels, so the first ones are representative).
"""

import argparse
import csv
import json
import math
import pathlib
import sqlite3
import statistics
import sys

import matplotlib.pyplot as plt
import numpy as np

VDIR = pathlib.Path(__file__).resolve().parent
REPO = VDIR.parents[5]
sys.path.insert(0, str(REPO))
from team_plots import stats, style  # noqa: E402

KERNEL = "qe_vloc_psi_k_acc"
VERS = ["v0_baseline", "v1_batched", "v3_nonorm", "v4_l2chunk", "v5_lean"]
SHORT = {"v0_baseline": "v0", "v1_batched": "v1", "v3_nonorm": "v3", "v4_l2chunk": "v4", "v5_lean": "v5"}
NAME = {"v0_baseline": "v0 per band", "v1_batched": "v1 batched", "v3_nonorm": "v3 no scale pass",
        "v4_l2chunk": "v4 L2 chunks", "v5_lean": "v5 fewer host ops"}
SIZES = {"M": "27x27", "L": "60x145", "XL": "132x225"}
SIZE_TXT = {"M": "M (27³ grid, 27 bands)", "L": "L (60³ grid, 145 bands)", "XL": "XL (132³ grid, 225 bands)"}
GPU = {"bw": 448e9, "fp64": 36 * 128 * 2 * 2.572e9 / 64, "fp32": 36 * 128 * 2 * 2.572e9, "l2": 32 * 2**20}

# Kernel classes, in stacking order; colours from the team's categorical palette (fixed per class).
CLASSES = ["cuFFT", "torch scale / copy / index", "zero-fill", "scatter", "V multiply", "gather-accumulate"]
CCOL = dict(zip(CLASSES, [style.BLUE, style.ORANGE, style.YELLOW, style.AQUA, style.GREEN, style.VIOLET]))
IDLE = "GPU idle (host)"


def kclass(name: str) -> str:
    n = name.lower()
    if "fft" in n:
        return "cuFFT"
    if "fillfunctor" in n or "fill_" in n and "kernel" not in n:
        return "zero-fill"
    if n.startswith("scatter_kernel") or n.startswith("fill_kernel"):
        return "scatter"
    if n.startswith("multiply_kernel"):
        return "V multiply"
    if n.startswith("accumulate_kernel"):
        return "gather-accumulate"
    return "torch scale / copy / index"  # at:: elementwise kernels: the out= scale pass, copies, nl[igk]


# ---------------------------------------------------------------- data
def ncu_rows(path: pathlib.Path) -> list[dict] | None:
    if not path.exists():
        return None
    lines = [ln for ln in path.read_text(errors="replace").splitlines() if ln.startswith('"')]
    if len(lines) < 3:
        return None
    head, units, *data = list(csv.reader(lines))
    out = []
    for d in data:
        r = {"_units": dict(zip(head, units))}
        for h, x in zip(head, d):
            r[h] = x
        r["class"] = kclass(r["Kernel Name"])
        out.append(r)
    return out


SCALE = {"": 1, "byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "inst": 1, "Kinst": 1e3, "Minst": 1e6,
         "Ginst": 1e9, "nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3, "second": 1, "%": 1, "ns": 1e-9,
         "us": 1e-6, "ms": 1e-3, "cycle": 1, "Kcycle": 1e3, "Mcycle": 1e6, "hz": 1, "Khz": 1e3, "Mhz": 1e6,
         "Ghz": 1e9, "cycle/second": 1, "Kcycle/second": 1e3, "Mcycle/second": 1e6, "Gcycle/second": 1e9,
         "warp": 1, "thread": 1, "block": 1}


def val(r: dict, m: str) -> float:
    s = r.get(m, "").replace(",", "").strip()
    if s in ("", "n/a"):
        return float("nan")
    u = r["_units"].get(m, "").strip()
    return float(s) * SCALE.get(u, 1)


def nsys_calls(path: pathlib.Path) -> list[dict] | None:
    """Per profiled call: wall (NVTX range), GPU busy (union of kernel intervals), busy per class, kernel count,
    CUDA API time on the host thread."""
    if not path.exists():
        return None
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    calls = []
    rng = c.execute("SELECT start, end, coalesce(text, (SELECT value FROM StringIds WHERE id = textId)) "
                    "FROM NVTX_EVENTS WHERE end IS NOT NULL ORDER BY start").fetchall()
    for s, e, t in rng:
        if not str(t).startswith("call") or str(t) == "call 0":  # harness path: call 0 is the warm-up call
            continue
        ks = c.execute("SELECT k.start, k.end, sn.value FROM CUPTI_ACTIVITY_KIND_KERNEL k "
                       "JOIN StringIds sn ON sn.id = k.demangledName WHERE k.start >= ? AND k.end <= ? ORDER BY k.start",
                       (s, e)).fetchall()
        busy, last, per = 0, s, {k: 0.0 for k in CLASSES}
        for a, b, n in ks:
            per[kclass(n)] += (b - a) * 1e-6
            a = max(a, last)
            if b > a:
                busy += b - a
                last = max(last, b)
        api = c.execute("SELECT sum(end - start) FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start >= ? AND end <= ?",
                        (s, e)).fetchone()[0] or 0
        calls.append(dict(wall=(e - s) * 1e-6, busy=busy * 1e-6, per=per, n=len(ks), api=api * 1e-6,
                          kernels=[((a - s) * 1e-6, (b - s) * 1e-6, kclass(n)) for a, b, n in ks]))
    return calls


def canon(db: pathlib.Path, preset: str) -> dict:
    """run label -> (median, lo, hi) ms of the latest validated row."""
    if not db.exists():
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = {}
    for run, reps in con.execute("SELECT run, reps_ms FROM canon WHERE kernel=? AND preset=? AND validated=1 "
                                 "AND run LIKE 'triton-%' ORDER BY ts_ms", (KERNEL, preset)):
        r = json.loads(reps)
        out[run.removeprefix("triton-")] = (stats.median(r), *stats.median_ci(r))
    return out


def md(path: pathlib.Path, title: str, head: list[str], rows: list[list], note: str = "") -> None:
    t = [f"# {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    t += ["| " + " | ".join(x if isinstance(x, str) else f"{x:.4g}" for x in r) + " |" for r in rows]
    if note:
        t += ["", note]
    path.with_suffix(".md").write_text("\n".join(t) + "\n")


def legend_below(ax, handles=None, labels=None, ncol=3):
    h, l = ax.get_legend_handles_labels() if handles is None else (handles, labels)
    ax.legend(h, l, ncol=ncol, loc="upper left", bbox_to_anchor=(-0.02, -0.16), handlelength=1.0,
              columnspacing=0.8, handletextpad=0.4)


# ---------------------------------------------------------------- figures
def fig_time_split(P, OUT, preset):
    """Q: where does one call's time go, per version? Stacked: kernel classes (nsys) + idle = harness - busy."""
    ct = canon(REPO / "profiling/canon.db", preset)
    rows, vs = [], []
    for v in VERS:
        calls = nsys_calls(prof_file(P, "nsys", v, preset, ext="sqlite"))
        if not calls or SHORT[v] not in ct:
            continue
        c = sorted(calls, key=lambda x: x["busy"])[len(calls) // 2]
        t = ct[SHORT[v]][0]
        rows.append((v, c, t))
        vs.append(v)
    if not rows:
        return
    fig, ax = plt.subplots(figsize=style.size("column", 0.62))
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for k in CLASSES + [IDLE]:
        w = np.array([c["per"][k] if k != IDLE else max(t - c["busy"], 0) for _, c, t in rows])
        if k != IDLE:
            # kernel classes can overlap a little in time; scale so classes sum to the busy union
            w = w * np.array([c["busy"] / max(sum(c["per"].values()), 1e-12) for _, c, _ in rows])
        if not w.any():
            continue
        kw = dict(color="white", edgecolor=style.TEXT2, hatch="////", linewidth=0.4) if k == IDLE else \
            dict(color=CCOL[k], edgecolor="white", linewidth=0.4)
        ax.barh(y, w, 0.66, left=left, label=k, **kw)
        left += w
    for yi, (_, c, t) in zip(y, rows):
        ax.text(t, yi, f" {t:.3g} ms", va="center", ha="left", fontsize=style.SMALL, color=style.TEXT)
    ax.set_yticks(y, [NAME[v] for v in vs])
    ax.set_xlim(0, max(t for *_, t in rows) * 1.22)
    style.axes(ax, grid="x")
    style.heading(ax, f"vloc_psi_k_acc, {preset}, fp64, RTX 5060 Ti", "Time of one call [ms], by what the GPU runs")
    legend_below(ax, ncol=3)
    style.save(fig, OUT / f"vloc_time_split_{preset}")
    plt.close(fig)
    md(OUT / f"vloc_time_split_{preset}", f"Where one call's time goes, {preset} (ms)",
       ["version", "harness median"] + CLASSES + ["GPU busy", IDLE, "kernels/call"],
       [[NAME[v], t] + [c["per"][k] for k in CLASSES] + [c["busy"], t - c["busy"], str(c["n"])] for v, c, t in rows],
       "Bar length = harness median (canon.db, 20 validated calls). Kernel classes = Nsight Systems kernel time of the "
       "median of 3 profiled calls; idle = harness median minus GPU busy time (the GPU waits for the host).")


def fig_timeline(P, OUT, preset):
    """Q: what does 'waiting for the host' look like? Kernels of one call on a time axis, v0 vs v5 (nsys)."""
    data = []
    for v in ("v0_baseline", "v5_lean"):
        calls = nsys_calls(prof_file(P, "nsys", v, preset, ext="sqlite"))
        if calls:
            data.append((v, sorted(calls, key=lambda x: x["wall"])[len(calls) // 2]))
    if len(data) < 2:
        return
    fig, axs = plt.subplots(len(data), 1, figsize=style.size("column", 0.55), sharex=True)
    tmax = max(c["wall"] for _, c in data)
    for ax, (v, c) in zip(axs, data):
        for a, b, k in c["kernels"]:
            ax.broken_barh([(a, max(b - a, tmax / 1500))], (0, 1), color=CCOL[k], linewidth=0)
        ax.set_yticks([0.5], [SHORT[v]])
        ax.set_ylim(0, 1)
        style.axes(ax, grid="x")
        ax.spines["left"].set_visible(False)
        ax.text(c["wall"], 0.5, f"  {c['busy'] / c['wall'] * 100:.0f}% busy", va="center", fontsize=style.SMALL)
    axs[-1].set_xlim(0, tmax * 1.18)
    axs[-1].set_xlabel("time since the call started [ms] (Nsight Systems, tracing adds host time)")
    style.heading(axs[0], f"vloc_psi_k_acc, {preset}, fp64: one call's GPU timeline", "kernels (coloured) and gaps (white)")
    present = [k for k in CLASSES if any(k == kk for _, c in data for *_, kk in c["kernels"])]
    from matplotlib.patches import Patch
    axs[-1].legend([Patch(color=CCOL[k]) for k in present], present, ncol=3, loc="upper left",
                   bbox_to_anchor=(-0.02, -0.75), handlelength=1.0, columnspacing=0.8)
    style.save(fig, OUT / f"vloc_timeline_{preset}")
    plt.close(fig)
    md(OUT / f"vloc_timeline_{preset}", f"One call under Nsight Systems, {preset}",
       ["version", "wall ms (traced)", "GPU busy ms", "busy %", "kernels", "CUDA API ms (host)"],
       [[NAME[v], c["wall"], c["busy"], c["busy"] / c["wall"] * 100, str(c["n"]), c["api"]] for v, c in data],
       "Median-wall of 3 profiled calls. Tracing slows the host side, so wall here > harness time; busy is exact.")


def prof_file(P, kind, v, preset, prec="fp64", ext="csv"):
    """The profile of v at preset: the harness-path one (profile.sh: <kind>_<v>_<preset>_<prec>) if present, else the
    older one_call.py one (<kind>_<v>_<ngrid>x<m>_<prec>; fp32 side experiment only)."""
    new = P / f"{kind}_{v}_{preset}_{prec}.{ext}"
    return new if new.exists() else P / f"{kind}_{v}_{SIZES[preset]}_{prec}.{ext}"


def counts(P, v, preset, prec="fp64"):
    return ncu_rows(prof_file(P, "ncu_counts", v, preset, prec))


def fig_dram(P, OUT, preset, prec="fp64", vers=VERS):
    """Q: how much DRAM traffic does one call cause, and which kernels cause it? (ncu, every kernel)."""
    rows = [(v, counts(P, v, preset, prec)) for v in vers]
    rows = [(v, r) for v, r in rows if r]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=style.size("column", 0.6 if len(rows) > 3 else 0.45))
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    tab = []
    for k in CLASSES:
        w = np.array([sum(val(x, "dram__bytes_op_read.sum") + val(x, "dram__bytes_op_write.sum")
                          for x in r if x["class"] == k) for _, r in rows]) / 1e9
        if w.any():
            ax.barh(y, w, 0.66, left=left, color=CCOL[k], label=k, edgecolor="white", linewidth=0.4)
        left += w
        tab.append(w)
    nnr = int(SIZES[preset].split("x")[0]) ** 3
    m = int(SIZES[preset].split("x")[1])
    item = 16 if prec == "fp64" else 8  # complex128 / complex64
    # One grid of all bands, read and written once per FFT dimension pass (3 passes x 2 transforms) is the
    # out-of-cache cuFFT floor; the compulsory traffic is just psi in, V in, hpsi in/out (tiny).
    floor = 2 * 3 * 2 * m * nnr * item / 1e9
    ax.axvline(floor, color=style.TEXT2, lw=0.8, ls="--")
    ax.text(floor, y[-1] - 0.55, " no reuse between FFT passes", fontsize=style.SMALL, color=style.TEXT2, va="center")
    for yi, l in zip(y, left):
        ax.text(l, yi, f" {l:.2f}", va="center", fontsize=style.SMALL)
    ax.set_yticks(y, [NAME[v] for v, _ in rows])
    ax.set_xlim(0, max(left.max(), floor) * 1.2)
    ax.set_ylim(y[-1] - 0.85, y[0] + 0.5)
    style.axes(ax, grid="x")
    style.heading(ax, f"vloc_psi_k_acc, {preset}, {prec}, RTX 5060 Ti", "DRAM traffic of one call [GB] (Nsight Compute)")
    legend_below(ax)
    name = f"vloc_dram_{preset}" + ("" if prec == "fp64" else f"_{prec}")
    style.save(fig, OUT / name)
    plt.close(fig)
    hit = [statistics.fmean([val(x, "lts__t_sector_hit_rate.pct") for x in r]) for _, r in rows]
    l2 = [sum(val(x, "lts__t_bytes.sum") for x in r) / 1e9 for _, r in rows]
    md(OUT / name, f"DRAM traffic of one call, {preset}, {prec} (GB)",
       ["version"] + CLASSES + ["total DRAM", "L2 traffic GB", "mean L2 hit %"],
       [[NAME[v]] + [t[i] for t in tab] + [left[i], l2[i], hit[i]] for i, (v, _) in enumerate(rows)],
       f"Reference line: {floor:.2f} GB = 2 transforms x 3 passes x read+write of all {m} bands' grids "
       f"({nnr} points x {item} B), i.e. no reuse between cuFFT passes. Below it, passes hit in L2.")


def fig_instructions(P, OUT, preset):
    """Q: how much work does the GPU execute per call (warp instructions), by kernel class?"""
    rows = [(v, counts(P, v, preset)) for v in VERS]
    rows = [(v, r) for v, r in rows if r]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=style.size("column", 0.6))
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    tab = []
    for k in CLASSES:
        w = np.array([sum(val(x, "smsp__inst_executed.sum") for x in r if x["class"] == k) for _, r in rows]) / 1e6
        if w.any():
            ax.barh(y, w, 0.66, left=left, color=CCOL[k], label=k, edgecolor="white", linewidth=0.4)
        left += w
        tab.append(w)
    for yi, l in zip(y, left):
        ax.text(l, yi, f" {l:.0f}", va="center", fontsize=style.SMALL)
    ax.set_yticks(y, [NAME[v] for v, _ in rows])
    ax.set_xlim(0, left.max() * 1.18)
    style.axes(ax, grid="x")
    style.heading(ax, f"vloc_psi_k_acc, {preset}, fp64, RTX 5060 Ti",
                  "Executed warp instructions per call [M] (Nsight Compute)")
    legend_below(ax)
    style.save(fig, OUT / f"vloc_instructions_{preset}")
    plt.close(fig)
    fl = []
    for v, r in rows:
        f = sum(val(x, "sm__sass_thread_inst_executed_op_dadd_pred_on.sum") + val(x, "sm__sass_thread_inst_executed_op_dmul_pred_on.sum")
                + 2 * val(x, "sm__sass_thread_inst_executed_op_dfma_pred_on.sum") for x in r)
        fl.append(f / 1e9)
    md(OUT / f"vloc_instructions_{preset}", f"Executed warp instructions per call, {preset} (M)",
       ["version"] + CLASSES + ["total", "kernels", "executed fp64 Gflop"],
       [[NAME[v]] + [t[i] for t in tab] + [left[i], str(len(r)), fl[i]] for i, (v, r) in enumerate(rows)])


def kernel_groups(r):
    """Group the kernels of one call into rows: each cuFFT kernel shape separately, our kernels by class."""
    g = {}
    for x in r:
        k = x["class"]
        g.setdefault(k, []).append(x)
    return g


def wmean(xs, m):
    w = [val(x, "gpu__time_duration.sum") for x in xs]
    v = [val(x, m) for x in xs]
    ok = [(a, b) for a, b in zip(w, v) if not math.isnan(b)]
    return sum(a * b for a, b in ok) / max(sum(a for a, _ in ok), 1e-30) if ok else float("nan")


def fig_pipes(P, OUT, preset, v="v5_lean"):
    """Q: what limits each kind of kernel: the FP64 unit, DRAM bandwidth, or issuing instructions?"""
    r = counts(P, v, preset)
    if not r:
        return
    g = kernel_groups(r)
    ks = [k for k in CLASSES if k in g]
    mets = [("sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active", "FP64 pipe busy", style.BLUE),
            ("dram__throughput.avg.pct_of_peak_sustained_elapsed", "DRAM bandwidth", style.ORANGE),
            ("smsp__issue_active.avg.pct_of_peak_sustained_active", "instruction issue", style.AQUA)]
    fig, ax = plt.subplots(figsize=style.size("column", 0.62))
    x = np.arange(len(ks))
    w = 0.26
    tab = []
    for j, (m, lab, col) in enumerate(mets):
        vals = [wmean(g[k], m) for k in ks]
        tab.append(vals)
        ax.bar(x + (j - 1) * w, vals, w * 0.92, color=col, label=lab)
        for xi, vv in zip(x + (j - 1) * w, vals):
            ax.text(xi, vv + 1.5, f"{vv:.0f}", ha="center", va="bottom", fontsize=style.SMALL - 1 if False else style.SMALL)
    ax.set_xticks(x, [k.replace("torch scale / copy / index", "torch\nscale/copy").replace("gather-", "gather-\n") for k in ks])
    ax.set_ylim(0, 110)
    ax.axhline(100, color=style.AXIS, lw=0.6)
    style.axes(ax, grid="y")
    style.heading(ax, f"vloc_psi_k_acc {SHORT[v]}, {preset}, fp64, RTX 5060 Ti",
                  "% of peak, time-weighted over the kernels of one call (Nsight Compute)")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(-0.02, -0.2), handlelength=1.0, columnspacing=0.8)
    style.save(fig, OUT / f"vloc_pipes_{preset}")
    plt.close(fig)
    share = {k: sum(val(x, "gpu__time_duration.sum") for x in g[k]) for k in ks}
    tot = sum(share.values())
    md(OUT / f"vloc_pipes_{preset}", f"Pipe and bandwidth use per kernel class, {SHORT[v]}, {preset}",
       ["kernel class", "share of GPU time %"] + [lab for _, lab, _ in mets],
       [[k, share[k] / tot * 100] + [t[i] for t in tab] for i, k in enumerate(ks)],
       "Each value is the duration-weighted mean over that class's kernels in one call. FP64 pipe = "
       "sm__pipe_fp64_cycles_active (% of peak while the SM is active); DRAM = dram__throughput (% of 448 GB/s "
       "over the kernel's duration); issue = smsp__issue_active.")


STALLS = [("tex_throttle", "FP64 queue full (TEX throttle)", style.BLUE),
          ("short_scoreboard", "waiting for an FP64 / shared-mem result", style.AQUA),
          ("barrier", "barrier (block-wide sync)", style.VIOLET),
          ("long_scoreboard", "waiting for memory (L2/DRAM)", style.RED),
          ("mio_throttle", "shared-mem / MIO queue full", style.MAGENTA),
          ("lg_throttle", "load/store queue full", style.ORANGE),
          ("drain", "draining stores at exit", style.YELLOW)]


def fig_stalls(P, OUT, preset, v="v5_lean"):
    """Q: when a warp cannot issue, what is it waiting for? (ncu PC sampling, --set full; samples summed per class,
    so longer kernels weigh more)."""
    r = ncu_rows(prof_file(P, "ncu_full", v, preset))
    if not r:
        return
    pre = "smsp__pcsamp_warps_issue_stalled_"
    allst = [m for m in r[0] if m.startswith(pre) and not m.endswith("_not_issued")]
    g = kernel_groups(r)
    ks = [k for k in CLASSES if k in g]
    tot = {k: sum(val(x, m) for x in g[k] for m in allst) for k in ks}
    fig, ax = plt.subplots(figsize=style.size("column", 0.62))
    y = np.arange(len(ks))[::-1]
    left = np.zeros(len(ks))
    acc = np.zeros(len(ks))
    tab = []
    for key, lab, col in STALLS + [(None, "other (incl. issuing)", style.AXIS)]:
        if key:
            vals = np.array([sum(val(x, pre + key) for x in g[k]) for k in ks])
            acc += vals
        else:
            vals = np.array([tot[k] for k in ks]) - acc
        share = vals / np.array([tot[k] for k in ks]) * 100
        tab.append(share)
        if share.max() < 0.5:
            continue
        ax.barh(y, share, 0.66, left=left, color=col, label=lab, edgecolor="white", linewidth=0.4)
        for yi, l0, sh in zip(y, left, share):
            if sh >= 9:
                ax.text(l0 + sh / 2, yi, f"{sh:.0f}", ha="center", va="center", fontsize=style.SMALL,
                        color=style.INSIDE_DARK if col in (style.YELLOW, style.AXIS, style.AQUA) else "white")
        left += share
    ax.set_yticks(y, [k.replace("torch scale / copy / index", "torch copy") for k in ks])
    ax.set_xlim(0, 100)
    style.axes(ax, grid="x")
    style.heading(ax, f"vloc_psi_k_acc {SHORT[v]}, {preset}, fp64, RTX 5060 Ti",
                  "Why warps wait: share of stalled samples [%]")
    legend_below(ax, ncol=2)
    style.save(fig, OUT / f"vloc_stalls_{preset}")
    plt.close(fig)
    md(OUT / f"vloc_stalls_{preset}", f"Stall reasons per kernel class, {SHORT[v]}, {preset} (% of PC samples)",
       ["kernel class", "kernels sampled", "samples"] + [s[1] for s in STALLS] + ["other"],
       [[k, str(len(g[k])), str(int(tot[k]))] + [t[i] for t in tab] for i, k in enumerate(ks)],
       f"Nsight Compute --set full (warp-state PC sampling, {pre}*), the first 40 kernels of one call (4 chunks of "
       "the same kernel sequence). On GeForce GPUs FP64 instructions are queued like texture/MIO work, so a full "
       "FP64 queue shows up as TEX throttle.")


def fig_roofline_csv(P, OUT, preset):
    """Rows for team_plots/roofline.py: USEFUL flops counted by hand, DRAM bytes from ncu."""
    ngrid, m = map(int, SIZES[preset].split("x"))
    nnr = ngrid**3
    useful = m * (2 * 5 * nnr * math.log2(nnr) + 6 * nnr)  # two complex 3-D FFTs (5 N log2 N) + complex*real V
    lines = ["label,flops,bytes,executed_flops"]
    for v in VERS:
        r = counts(P, v, preset)
        if not r:
            continue
        b = sum(val(x, "dram__bytes_op_read.sum") + val(x, "dram__bytes_op_write.sum") for x in r)
        ex = sum(val(x, "sm__sass_thread_inst_executed_op_dadd_pred_on.sum") + val(x, "sm__sass_thread_inst_executed_op_dmul_pred_on.sum")
                 + 2 * val(x, "sm__sass_thread_inst_executed_op_dfma_pred_on.sum") for x in r)
        lines.append(f"{SHORT[v]},{useful:.6g},{b:.6g},{ex:.6g}")
    (OUT / f"vloc_roofline_{preset}.csv").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT / f'vloc_roofline_{preset}.csv'} (useful flops {useful / 1e9:.3f} G)")


def fig_fp32(OUT):
    """Q: what does fp64 cost? Harness medians fp64 vs fp32 per version and preset (both validated)."""
    d64, d32 = REPO / "profiling/canon.db", REPO / "profiling/canon_fp32.db"
    if not d32.exists():
        return
    pres = ["S", "M", "L", "XL"]
    vs = [SHORT[v] for v in VERS]
    t64 = {p: canon(d64, p) for p in pres}
    t32 = {p: canon(d32, p) for p in pres}
    pres = [p for p in pres if t32[p]]
    fig, ax = plt.subplots(figsize=style.size("column", 0.62))
    x = np.arange(len(pres))
    sel = [v for v in ("v0", "v5") if all(v in t32[p] and v in t64[p] for p in pres)]
    w = 0.36
    rows = []
    for j, v in enumerate(sel):
        r = [t64[p][v][0] / t32[p][v][0] for p in pres]
        lo = [t64[p][v][1] / t32[p][v][2] for p in pres]
        hi = [t64[p][v][2] / t32[p][v][1] for p in pres]
        col = style.BLUE_RAMP[2] if v == "v0" else style.BLUE_RAMP[8]
        ax.bar(x + (j - 0.5) * w, r, w * 0.92, color=col, label=f"{v}: fp64 time / fp32 time",
               yerr=[np.array(r) - lo, np.array(hi) - r], error_kw=dict(lw=0.6, capsize=1.5, ecolor=style.TEXT2))
        for xi, rr, p in zip(x + (j - 0.5) * w, r, pres):
            ax.text(xi, rr * 1.05, f"{rr:.1f}x", ha="center", va="bottom", fontsize=style.SMALL)
            ax.text(xi, 1.03, f"{t32[p][v][0]:.3g}", ha="center", va="bottom", fontsize=style.SMALL - 1,
                    color="white", rotation=90)
    for p in pres:
        for v in vs:
            if v in t32[p] and v in t64[p]:
                rows.append([p, v, t64[p][v][0], t32[p][v][0], t64[p][v][0] / t32[p][v][0]])
    ax.set_yscale("log", base=2)
    ax.axhline(1, color=style.AXIS, lw=0.6)
    ax.set_xticks(x, pres)
    ax.set_ylim(0.8, max(r[-1] for r in rows) * 1.6)
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}x"))
    style.axes(ax, grid="y")
    style.heading(ax, "vloc_psi_k_acc, fp64 vs fp32, RTX 5060 Ti", "How much faster the same version runs in fp32 (log2)")
    ax.legend(loc="upper left", ncol=1)
    style.save(fig, OUT / "vloc_fp32")
    plt.close(fig)
    md(OUT / "vloc_fp32", "fp64 vs fp32 harness medians (ms)", ["preset", "version", "fp64 ms", "fp32 ms", "ratio"], rows,
       "Both from run-framework, validated, 20 timed calls (canon.db / canon_fp32.db). Numbers in the bars: fp32 ms.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prof", type=pathlib.Path, default=REPO / "results/vloc_prof")
    ap.add_argument("--out", type=pathlib.Path, default=VDIR / "figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    style.use()
    for p in ("M", "L"):
        fig_time_split(a.prof, a.out, p)
        fig_timeline(a.prof, a.out, p)
    fig_dram(a.prof, a.out, "L")
    for p in ("L", "XL"):
        fig_dram(a.prof, a.out, p, "fp32", ["v3_nonorm", "v4_l2chunk", "v5_lean"])
    fig_instructions(a.prof, a.out, "L")
    fig_pipes(a.prof, a.out, "L")
    fig_stalls(a.prof, a.out, "L")
    fig_roofline_csv(a.prof, a.out, "L")
    fig_fp32(a.out)


if __name__ == "__main__":
    main()
