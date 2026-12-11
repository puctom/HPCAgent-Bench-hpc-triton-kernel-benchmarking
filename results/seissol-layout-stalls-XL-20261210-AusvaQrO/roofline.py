"""Rebuild the whole-update scalar FP32 roofline from this run's ledger and NCU counters."""
import csv
import json
import hashlib
import sqlite3
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hpcagent_bench.stats.summary import median_ci

root = Path(__file__).resolve().parent
names = {"original": ("Dense baseline", "#a05514"), "columnruns": ("Sparse optimized", "#007283")}
read_metric = "dram__bytes_op_read.sum"
write_metric = "dram__bytes_op_write.sum"
rows = []
points = {}

def numeric(value):
    return float(value.replace(",", ""))

with sqlite3.connect((root / "pair-ledger.db").as_uri() + "?mode=ro", uri=True) as db:
    for arm in names:
        with (root / f"{arm}-traffic.csv").open() as f:
            reader = csv.DictReader(line for line in f if line.startswith('"'))
            units = next(reader)
            counters = list(reader)
        assert units[read_metric] == units[write_metric] == "byte"
        stages = Counter(r["Kernel Name"] for r in counters)
        expected = {"_flux": 1, "_stiffness": 1} if arm == "original" else {"_pack": 1, "_pack_flux": 1, "_stiffness": 173, "_flux": 173}
        assert stages == expected, stages
        reads, writes = (sum(numeric(r[m]) for r in counters) for m in (read_metric, write_metric))
        arithmetic = {op: int(sum(numeric(r[f"smsp__sass_thread_inst_executed_op_{op}_pred_on.sum"]) for r in counters))
                      for op in ("fadd", "fmul", "ffma")}
        assert sum(numeric(r["sm__inst_executed_pipe_tensor.sum"]) for r in counters) == 0
        flop = arithmetic["fadd"] + arithmetic["fmul"] + 2 * arithmetic["ffma"]
        assert flop > 0
        timings = []
        for order in ("r1", "r2"):
            label = f"{arm}-XL-{order}"
            mid, status, verified, sources = db.execute("SELECT measurement_id,status,validated,sources FROM measurements WHERE run=?", (label,)).fetchone()
            assert status == "ok" and verified
            digest = hashlib.sha256((root / "sources" / f"{arm}.py").read_bytes()).hexdigest()
            assert digest in json.loads(sources).values()
            samples = np.array([r[0] for r in db.execute("SELECT device_ms FROM timing_samples WHERE measurement_id=? ORDER BY sample_index", (mid,))])
            assert len(samples) == 20
            timings.append(samples)
            median, low, high, _ = median_ci(samples, drop=False, method="percentile", seed=0, n_resamples=9999)
            rows.append(dict(variant=arm, round=order, median_ms=median, ci_low_ms=low, ci_high_ms=high,
                             variance_ms2=samples.var(ddof=1), read_bytes=reads, write_bytes=writes,
                             **arithmetic, executed_fp32_flop=flop, intensity=flop/(reads+writes), tflops=flop/median/1e9))
        rng = np.random.default_rng(0)
        bootstrap = np.mean([np.median(rng.choice(t, (9999, 20)), axis=1) for t in timings], axis=0)
        time = np.mean(np.median(timings, axis=1))
        points[arm] = (flop, reads+writes, time, *np.quantile(bootstrap, [.025, .975]))

with (root / "roofline.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)

fig, ax = plt.subplots(figsize=(8.5, 5.2))
fig.subplots_adjust(left=.11, right=.95, bottom=.25, top=.86)
fig.suptitle("SeisSol volume update on RTX 5060 Ti", x=.11, ha="left", fontsize=16, fontweight="bold")
x = np.geomspace(.35, 256, 500)
peak = 4608 * 2 * 2.57 / 1000
ax.loglog(x, np.minimum(.448*x, peak), color="#162638", label="Theoretical FP32 roof", lw=1.7)
ax.axvline(peak/.448, color="#a8b2b8", ls=":", lw=1)
ax.annotate("23.7 TFLOP/s · peak FP32", (116,peak), xytext=(0,-14), textcoords="offset points",
            ha="center", color="#162638", fontsize=9)
ax.annotate("448 GB/s · peak DRAM bandwidth", (2.4,.448*2.4), xytext=(-5,21),
            textcoords="offset points", ha="center", rotation=24, color="#334655", fontsize=9)
for arm, (label, color) in names.items():
    flop, size, ms, low, high = points[arm]
    intensity, rate = flop/size, flop/ms/1e9
    ax.errorbar(intensity, rate, yerr=[[rate-flop/high/1e9],[flop/low/1e9-rate]],
                fmt="o", markersize=8, color=color, capsize=4)
    ax.annotate(f"{label} · {ms:.1f} ms", (intensity,rate), xytext=(10, 6 if arm == "columnruns" else -12), textcoords="offset points", color=color)
ax.set(xlim=(.35,256), ylim=(.075,35), xlabel="Arithmetic intensity (FLOP per measured DRAM byte)", ylabel="Executed FP32 throughput (TFLOP/s)")
from matplotlib.ticker import FixedLocator, FormatStrFormatter
ax.xaxis.set_major_locator(FixedLocator([.5,1,2,4,8,16,32,64,128,256]))
ax.yaxis.set_major_locator(FixedLocator([.1,.25,.5,1,2,4,8,16,23.7]))
ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
ax.grid(True, which="major", color="#dce2e7", lw=.7)
ax.legend(loc="upper left", fontsize=9, frameon=False)
fig.text(.11,.095,"XL · 442,500 cells · FP32 · Predicated-on FP32 adds + multiplies + 2 × fused multiply-adds, including the Q update.",fontsize=9)
fig.text(.11,.05,"Mean of two round medians, 20 calls each. Bars show 95% timing bootstrap intervals. One DRAM capture per arm.",fontsize=8.7)
for ext in ("pdf","png"):
    fig.savefig(root / f"roofline.{ext}",dpi=220)
