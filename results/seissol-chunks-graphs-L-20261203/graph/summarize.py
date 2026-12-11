"""Summarize retained whole-call samples and draw per-round median intervals."""
import csv
import hashlib
import json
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
labels = {'c1024_ordinary': '1024 cells, ordinary', 'c1024_eager': '1024 cells, eager', 'c1024_graph': '1024 cells, graph', 'c2048_ordinary': '2048 cells, ordinary', 'c2048_eager': '2048 cells, eager', 'c2048_graph': '2048 cells, graph', 'c2560_ordinary': '2560 cells, ordinary', 'c2560_eager': '2560 cells, eager', 'c2560_graph': '2560 cells, graph'}
with sqlite3.connect(f"{(out/'ledger.db').as_uri()}?mode=ro", uri=True) as conn:
    runs = conn.execute("SELECT run, status, validated, measurement_id FROM measurements ORDER BY run").fetchall()
    assert len(runs) == 2 * len(labels)
    assert {r[0] for r in runs} == {f"{n}-r{i}" for n in labels for i in (1, 2)}
    for run, sources in conn.execute("SELECT run, sources FROM measurements"):
        name = run.split("-")[0]
        digest = hashlib.sha256((out / "sources" / f"{name}.py").read_bytes()).hexdigest()
        matches = [v for k, v in json.loads(sources).items() if k.endswith("/seissol_tensor_contraction_triton.py")]
        assert matches == [digest]
        checks = json.loads((out / f"{name}-checks.json").read_text())
        assert len(checks) == 34 and all(row["passed"] for row in checks)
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
style.apply()
fig, ax = plt.subplots(figsize=(9.2, 5.4))
for r, marker, color in [(1,"o","#174b74"),(2,"s","#ad541c")]:
    for i, name in enumerate(labels):
        med, low, high, _ = results[f"{name}-r{r}", "device"]
        y = len(labels)-1-i+(0.105 if r==1 else -0.105)
        ax.errorbar(med, y, xerr=[[med-low],[high-med]], fmt=marker, color=color, capsize=3, label=f"Round {r}" if i==0 else None)
        ax.annotate(f"{med:.2f}", (high,y), xytext=(7,0), textcoords="offset points", va="center", fontsize=9)
ax.set_yticks(list(range(len(labels)-1,-1,-1)),labels.values())
ax.set_ylim(-.5,len(labels)-.5)
ax.set_xlim(0,max(x[0] for (label,timer),x in results.items() if timer=="device")*1.19)
ax.set_xlabel("Whole-call GPU time (ms)")
ax.set_title("SeisSol volume update on RTX 5060 Ti",loc="left")
ax.legend(loc="lower right", fontsize=9, frameon=False)
ax.grid(axis="x",alpha=.25)
fig.text(.02,.015,"FP32 · L · 90,762 elements · 20 calls per round · median and 95% bootstrap interval",fontsize=9)
fig.tight_layout(rect=(0,.05,1,1))
for suffix in ("png","pdf"):
    fig.savefig(out/f"runtime.{suffix}",dpi=220,bbox_inches="tight")
