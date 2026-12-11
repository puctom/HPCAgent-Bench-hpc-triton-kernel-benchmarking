"""Summarize retained whole-call samples and draw per-round median intervals."""
import csv
import sqlite3
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from hpcagent_bench.stats import style
from hpcagent_bench.stats.summary import median_ci

out = Path(sys.argv[1]).resolve()
labels = {"original": "Original port", "fma": "+ stiffness FMA", "stiffness": "Sparse stiffness", "both": "Sparse stiffness and flux", "fused": "Fused sparse stiffness + dense flux"}
with sqlite3.connect(f"{(out/'ledger.db').as_uri()}?mode=ro&immutable=1", uri=True) as conn:
    runs = conn.execute("SELECT run, status, validated, measurement_id FROM measurements ORDER BY run").fetchall()
    assert len(runs) == 10
    results = {}
    for label, status, valid, mid in runs:
        assert (status, valid) == ("ok", 1)
        samples = conn.execute("SELECT host_ms, device_ms FROM timing_samples WHERE measurement_id=? ORDER BY sample_index", (mid,)).fetchall()
        assert len(samples) == 20
        for timer, values in zip(("host", "device"), zip(*samples)):
            median, low, high, _ = median_ci(values, drop=False, method="percentile", seed=0, n_resamples=9999)
            results[label,timer] = (median, low, high, np.var(values, ddof=1))
with (out/"whole-summary.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(["run", "timer", "median_ms", "ci95_low_ms", "ci95_high_ms", "variance_ms2"])
    for key, values in results.items():
        writer.writerow([*key, *values])
best = min(labels, key=lambda n: np.mean([results[f"{n}-r{i}","device"][0] for i in (1,2)]))
(out/"winner.txt").write_text(best+"\n")
style.apply()
fig, ax = plt.subplots(figsize=(9.2, 5.4))
for r, marker, color in [(1,"o","#174b74"),(2,"s","#ad541c")]:
    for i, name in enumerate(labels):
        med, low, high, _ = results[f"{name}-r{r}", "device"]
        y = 4-i+(0.105 if r==1 else -0.105)
        ax.errorbar(med, y, xerr=[[med-low],[high-med]], fmt=marker, color=color, capsize=3, label=f"Round {r}" if i==0 else None)
        ax.annotate(f"{med:.2f}", (high,y), xytext=(7,0), textcoords="offset points", va="center", fontsize=9)
ax.set_yticks([4,3,2,1,0],labels.values())
ax.set_ylim(-.5,4.5)
ax.set_xlim(0,max(x[0] for (label,timer),x in results.items() if timer=="device")*1.19)
ax.set_xlabel("Whole-call GPU time (ms)")
ax.set_title("SeisSol volume update on RTX 5060 Ti",loc="left")
ax.legend(loc="lower right", fontsize=9, frameon=False)
ax.grid(axis="x",alpha=.25)
fig.text(.02,.015,"FP32 · L · 90,762 elements · 20 calls per round · median and 95% bootstrap interval",fontsize=9)
fig.tight_layout(rect=(0,.05,1,1))
for suffix in ("png","pdf"):
    fig.savefig(out/f"runtime.{suffix}",dpi=220,bbox_inches="tight")
