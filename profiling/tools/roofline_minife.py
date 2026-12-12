# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Roofline of the minife versions at XL (RTX 5060 Ti, fp64), measured and theoretical.

Measured point per version: fp64 flops (DADD + DMUL + 2 DFMA thread instructions) and DRAM bytes (read + write) of
EVERY kernel of one full call, from Nsight Compute counters (roofline_counters.sh ->
profiling/minife/roofline/<v>_XL.csv). Theoretical point: the algorithm's flops and the compulsory DRAM traffic
(every array touched once per kernel, x once per SpMV: a perfect cache) for that version's kernel sequence.
Performance = flops / median time per call from the harness CLI (profiling/canon.db, run triton-<version>; wall time of the
call incl. GPU idle). Writes profiling/minife/roofline/roofline_XL.{pdf,png,md,json}. Login
node, no GPU:

    python profiling/tools/roofline_minife.py
"""

import csv
import json
import math
import pathlib
import sqlite3
import statistics
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from plot_profile import GRID, TEXT, TEXT2  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
P = ROOT / "profiling" / "minife"
OUT = P / "roofline"
VERSIONS = ("v0", "v1a", "v1b", "v2a", "v2b", "v3", "v4", "v5", "v6", "v7", "v8")
FUSED = {"v6", "v8"}
INT32 = {"v4", "v5", "v6", "v7", "v8"}

# Problem (XL) and call structure: 2 CG solves, 101 iterations; 99 of them have k >= 2 (dot r.r + update_p).
N, NNZ, NNZ_PADDED = 7189057, 192100033, 7189057 * 27
ITERS, ITERS_K2, SOLVES = 101, 99, 2
B = 8  # fp64

# Machine: DRAM 448 GB/s; fp64 = 1/64 of fp32; fp32 = 36 SMs x 128 lanes x 2 flops x 2.572 GHz (boost seen in the run).
PEAK_BW = 448e9
PEAK_FP64 = 36 * 128 * 2 * 2.572e9 / 64


def theory(v: str) -> dict:
    """Algorithmic flops and compulsory DRAM bytes of one call of version v (see the module docstring)."""
    idx = 4 if v in INT32 else 8
    spmv = NNZ * (B + idx) + (N + 1) * 8 + 2 * N * B  # values + cols, row offsets, x once, y
    n_spmv = ITERS + SOLVES
    setup = SOLVES * (3 + 2) * N * B  # residual r = b - Ax (b, Ax, r) and p = r, per solve
    if v in FUSED:  # p.Ap in the SpMV, r.r in update_xr: only the setup r.r is a dot
        dots = SOLVES * N * B
        updates = (ITERS * 6 + ITERS_K2 * 3) * N * B  # update_xr + update_p
    else:
        dots = (ITERS * 2 + (ITERS_K2 + SOLVES) * 1) * N * B  # p.Ap (2 vectors), r.r (1 vector)
        updates = (ITERS * 6 + ITERS_K2 * 3) * N * B  # update_x + update_r (3 each), update_p (3)
    cast = NNZ_PADDED * (8 + 4) if v in INT32 else 0  # cols int64 -> int32, once per call
    nbytes = n_spmv * spmv + setup + dots + updates + cast
    flops = (n_spmv * 2 * NNZ  # SpMV: one multiply-add per nonzero
             + (ITERS + ITERS_K2 + SOLVES) * 2 * N  # dot products
             + (ITERS * 2 + ITERS_K2) * 2 * N  # vector updates (axpy-type)
             + SOLVES * N)  # residual
    return {"flops": flops, "bytes": nbytes}


UNIT = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "Tbyte": 1e12, "KB": 1e3, "MB": 1e6, "GB": 1e9,
        "inst": 1, "Kinst": 1e3, "Minst": 1e6, "Ginst": 1e9, "ns": 1e-9, "usecond": 1e-6, "us": 1e-6,
        "msecond": 1e-3, "ms": 1e-3, "nsecond": 1e-9, "second": 1, "s": 1, "": 1}


def measured(path: pathlib.Path) -> dict:
    """Sum the counters over all kernels of the captured call (ncu --csv --page raw: header, units, one row per
    kernel). Units are converted to base units (bytes, instructions, seconds)."""
    lines = [ln for ln in path.read_text().splitlines() if ln.startswith('"')]  # skip ncu's own log lines
    rows = list(csv.reader(lines))
    head, units, data = rows[0], rows[1], rows[2:]
    col = {name: i for i, name in enumerate(head)}

    def total(metric: str) -> float:
        i = col[metric]
        scale = UNIT.get(units[i].strip())
        if scale is None:
            raise ValueError(f"unknown unit {units[i]!r} for {metric}")
        return sum(float(r[i].replace(",", "")) * scale for r in data if r[i].strip() not in ("", "n/a"))

    pre = "sm__sass_thread_inst_executed_op_"
    flops = (total(pre + "dadd_pred_on.sum") + total(pre + "dmul_pred_on.sum")
             + 2 * total(pre + "dfma_pred_on.sum"))
    return {"kernels": len(data), "flops": flops,
            "dram_bytes": total("dram__bytes_op_read.sum") + total("dram__bytes_op_write.sum"),
            "l2_bytes": total("lts__t_bytes.sum"), "kernel_time_s": total("gpu__time_duration.sum")}


DB = sqlite3.connect(f"file:{ROOT / 'profiling' / 'canon.db'}?mode=ro", uri=True)


def results() -> dict:
    """Per version: time, theoretical and measured flops/bytes, intensities, performance (see the module docstring)."""
    res = {}
    for v in VERSIONS:
        row = DB.execute("SELECT reps_ms FROM canon WHERE kernel='minife' AND preset='XL' AND run=? AND validated",
                         (f"triton-{v}",)).fetchone()
        t = statistics.median(json.loads(row[0])) / 1e3  # the CLI's median, validated run
        th, me = theory(v), measured(OUT / f"{v}_XL.csv")
        res[v] = {"time_s": t, "theory": th, "measured": me,
                  "ai_theory": th["flops"] / th["bytes"], "ai_measured": me["flops"] / me["dram_bytes"],
                  "gflops_theory": th["flops"] / t / 1e9, "gflops_measured": me["flops"] / t / 1e9,
                  "dram_gbs": me["dram_bytes"] / t / 1e9, "traffic_ratio": me["dram_bytes"] / th["bytes"],
                  "flop_ratio": me["flops"] / th["flops"]}

    return res


def draw(fig: plt.Figure, ax: plt.Axes, zx: plt.Axes, res: dict) -> None:
    """The roofline on ax (executed flops filled, useful flops hollow) and the zoom on the useful points on zx."""
    cmap = plt.get_cmap("Blues")
    color = {v: cmap(0.35 + 0.6 * i / (len(VERSIONS) - 1)) for i, v in enumerate(VERSIONS)}  # ordinal: light -> dark
    ridge = PEAK_FP64 / PEAK_BW
    for a, (x0, x1, y0, y1) in ((ax, (0.05, 30, 1, 800)), (zx, (0.105, 0.17, 2, 100))):
        xs = [x0 * (x1 / x0) ** (k / 200) for k in range(201)]
        a.plot(xs, [min(PEAK_FP64, x * PEAK_BW) / 1e9 for x in xs], color=TEXT, linewidth=1.0)
        for v in VERSIONS:
            r = res[v]
            if a is ax:  # executed-flop points and the joining lines only in the full view
                a.plot([r["ai_theory"], r["ai_measured"]], [r["gflops_theory"], r["gflops_measured"]],
                       color=color[v], linewidth=0.7)
                a.plot(r["ai_measured"], r["gflops_measured"], "o", color=color[v], ms=4.5, mec="white", mew=0.5)
            a.plot(r["ai_theory"], r["gflops_theory"], "o", mfc="white", mec=color[v], ms=4.5, mew=0.9)
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlim(x0, x1)
        a.set_ylim(y0, y1)
        a.grid(which="major", color=GRID, linewidth=0.5)
        a.set_xlabel("arithmetic intensity (fp64 flop / DRAM byte)", color=TEXT2)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=TEXT2, width=0.6, length=2)
    ax.set_ylabel("GFLOP/s (fp64)", color=TEXT2)
    fig.canvas.draw()  # angle of the DRAM roof on screen, from the axes' actual size
    p0, p1 = ax.transData.transform([(0.055, 0.055 * PEAK_BW / 1e9), (0.5, 0.5 * PEAK_BW / 1e9)])
    angle = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.text(0.056, 0.056 * PEAK_BW / 1e9 * 1.35, f"DRAM {PEAK_BW / 1e9:.0f} GB/s", rotation=angle, fontsize=6,
            color=TEXT2, rotation_mode="anchor")
    ax.text(ridge * 1.2, PEAK_FP64 / 1e9 * 1.15, f"fp64 peak {PEAK_FP64 / 1e9:.0f} GFLOP/s", fontsize=6, color=TEXT2)
    ax.add_patch(plt.Rectangle((0.105, 2), 0.065, 98, fill=False, edgecolor=TEXT2, linewidth=0.5, linestyle="--"))
    ax.set_title("(a) Executed flops (filled) vs useful flops (hollow)", fontsize=7, loc="left", color=TEXT)
    zx.set_title("(b) Zoom: useful flops, compulsory traffic", fontsize=7, loc="left", color=TEXT)
    # labels: groups where points (nearly) coincide; (a) at the executed-flop points, (b) at the useful-flop points
    for text, v, off in (("v0", "v0", (5, -3)), ("v1a, v1b", "v1a", (5, -6)), ("v2a\u2013v6", "v6", (5, -2)),
                         ("v7", "v7", (5, -5)), ("v8", "v8", (-11, 3))):
        r = res[v]
        ax.annotate(text, (r["ai_measured"], r["gflops_measured"]), xytext=off, textcoords="offset points",
                    fontsize=5.5, color=TEXT)
    for text, v, off in (("v0", "v0", (5, -2)), ("v1a", "v1a", (5, -4)), ("v1b", "v1b", (5, 0)),
                         ("v2a", "v2a", (5, -5)), ("v2b, v3", "v3", (5, 1)), ("v4, v5", "v5", (5, -3)),
                         ("v6", "v6", (5, -3)), ("v7", "v7", (-12, 1)), ("v8", "v8", (5, -2))):
        r = res[v]
        zx.annotate(text, (r["ai_theory"], r["gflops_theory"]), xytext=off, textcoords="offset points",
                    fontsize=5.5, color=TEXT)
    zx.text(0.107, 0.107 * PEAK_BW / 1e9 * 1.1, "100%", fontsize=5.5, color=TEXT2, ha="left")
    zx.set_xticks([0.11, 0.13, 0.15, 0.17], ["0.11", "0.13", "0.15", "0.17"])
    zx.minorticks_off()
    for pct in (25, 50, 100):  # fractions of the DRAM roof in the zoom
        if pct < 100:
            xs2 = [0.105, 0.17]
            zx.plot(xs2, [x * PEAK_BW * pct / 100 / 1e9 for x in xs2], color=TEXT2, linewidth=0.5, linestyle=":")
            zx.text(0.135, 0.135 * PEAK_BW * pct / 100 / 1e9 * 1.06, f"{pct}%", fontsize=5.5, color=TEXT2,
                    ha="center")


def main() -> None:
    res = results()
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})
    fig, (ax, zx) = plt.subplots(1, 2, figsize=(7.16, 2.5), gridspec_kw={"width_ratios": [1, 1]})
    draw(fig, ax, zx, res)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "roofline_XL.pdf", bbox_inches="tight")
    fig.savefig(OUT / "roofline_XL.png", dpi=200, bbox_inches="tight")

    (OUT / "roofline_XL.json").write_text(json.dumps(
        {"peak_bw": PEAK_BW, "peak_fp64": PEAK_FP64, "versions": res}, indent=1) + "\n")
    hdr = ("| Version | kernels | time (ms) | flops meas. (G) | flops theory (G) | DRAM meas. (GB) | compulsory (GB) | "
           "meas./compulsory | L2 (GB) | AI meas. | AI theory | GFLOP/s | DRAM GB/s (% of 448) |")
    lines = [f"# minife roofline, XL (RTX 5060 Ti, fp64; peak fp64 {PEAK_FP64 / 1e9:.0f} GFLOP/s, DRAM 448 GB/s)", "",
             hdr, "|" + "---|" * 13]
    for v in VERSIONS:
        r, me, th = res[v], res[v]["measured"], res[v]["theory"]
        lines.append(f"| {v} | {me['kernels']} | {r['time_s'] * 1e3:,.1f} | {me['flops'] / 1e9:.1f} | "
                     f"{th['flops'] / 1e9:.1f} | {me['dram_bytes'] / 1e9:.1f} | {th['bytes'] / 1e9:.1f} | "
                     f"{r['traffic_ratio']:.2f} | {me['l2_bytes'] / 1e9:.1f} | {r['ai_measured']:.3f} | "
                     f"{r['ai_theory']:.3f} | {r['gflops_measured']:.1f} | {r['dram_gbs']:.0f} "
                     f"({100 * r['dram_gbs'] / 448:.0f}%) |")
    (OUT / "roofline_XL.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
