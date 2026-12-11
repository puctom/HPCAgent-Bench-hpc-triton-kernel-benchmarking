"""Summarize retained whole-call samples and draw per-round median intervals."""
import csv
import hashlib
import json
import math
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
labels = {
    "unblocked": "Unblocked sparse stiffness",
    "blocked_ordinary": "2,560-cell blocks, ordinary",
    "blocked_eager": "2,560-cell blocks, preallocated",
    "blocked_graph": "2,560-cell blocks, graph",
    "reuse_graph": "2,560-cell blocks, row reuse + graph",
}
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
        assert any(row["batch"] == 442500 and row["dtype"] == "float32" for row in checks)
    results = {}
    raw_samples = []
    for label, status, valid, mid in runs:
        assert (status, valid) == ("ok", 1)
        samples = conn.execute("SELECT sample_index, host_ms, device_ms FROM timing_samples WHERE measurement_id=? ORDER BY sample_index", (mid,)).fetchall()
        assert len(samples) == 20
        raw_samples.extend((label, *sample) for sample in samples)
        for timer, values in zip(("host", "device"), zip(*(sample[1:] for sample in samples)), strict=True):
            median, low, high, _ = median_ci(values, drop=False, method="percentile", seed=0, n_resamples=9999)
            results[label,timer] = (median, low, high, np.var(values, ddof=1))
with (out / "samples.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["run", "sample_index", "host_ms", "device_ms"])
    writer.writerows(raw_samples)
with (out/"whole-summary.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(["run", "timer", "median_ms", "ci95_low_ms", "ci95_high_ms", "variance_ms2"])
    for key, values in results.items():
        writer.writerow([*key, *values])
def setup(run):
    records = [json.loads(line) for line in (out / f"{run}-setup.jsonl").read_text().splitlines()]
    assert len(records) == 2
    return records


with (out / "graph-payback.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["round", "plan", "control", "capture_ms", "extra_through_first_update_ms",
                     "steady_host_saving_ms", "updates_to_payback"])
    for round_id in (1, 2):
        graph = f"blocked_graph-r{round_id}"
        for arm in ("blocked_ordinary", "blocked_eager"):
            control = f"{arm}-r{round_id}"
            saving = results[control, "host"][0] - results[graph, "host"][0]
            plans = zip(setup(graph), setup(control), strict=True)
            for phase, (captured, eager) in enumerate(plans, 1):
                capture = captured["capture_instantiate_ms"]
                extra = (capture + captured["scratch_ms"] - eager.get("scratch_ms", 0)
                         + captured["first_bound_call_ms"] - eager["first_bound_call_ms"])
                updates = 1 + max(0, math.ceil(extra / saving)) if saving > 0 else None
                writer.writerow([round_id, phase, arm, capture, extra, saving, updates])

style.apply()
fig, ax = plt.subplots(figsize=(9.2, 4.2))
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
fig.text(.02,.015,"FP32 · XL · 442,500 elements · 20 calls per round · median and 95% bootstrap interval",fontsize=9)
fig.tight_layout(rect=(0,.05,1,1))
for suffix in ("png","pdf"):
    fig.savefig(out/f"runtime.{suffix}",dpi=220,bbox_inches="tight")
