import csv
import json
import statistics
from pathlib import Path

import numpy as np
from hpcagent_bench.stats import palette, style
from hpcagent_bench.stats.figures import runtime_comparison
import matplotlib.pyplot as plt

run = Path(__file__).resolve().parent
measured = json.loads((run / "measurements.json").read_text())
traces = json.loads((run / "trace-analysis.json").read_text())
summary = []
for record in measured:
    row = {key: record[key] for key in ("variant", "mode", "preset", "input_bytes", "output_bytes")}
    for scope in ("call", "setup_and_call", "graph_call"):
        row[scope + "_host_ms"] = statistics.median(record[scope]["python"])
        row[scope + "_event_ms"] = statistics.median(record[scope]["native"])
    row["setup_remainder_ms"] = row["setup_and_call_host_ms"] - row["call_host_ms"]
    row["setup_remainder_pct"] = 100 * row["setup_remainder_ms"] / row["setup_and_call_host_ms"]
    summary.append(row)
with (run / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader(); writer.writerows(summary)
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

style.apply()
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw={"width_ratios": [1.7, 1]})
colors = [palette.framework_color("numpy"), palette.framework_color("triton"), style.MUTED]
scopes = [("dense", "S"), ("pattern", "S"), ("dense", "M"), ("pattern", "M")]
fractions = []
for mode, preset in scopes:
    trace = next(t for t in traces if t["file"] == f"optimized-{mode}-{preset}.sqlite")
    parts = []
    for rep in range(3):
        setup = next(p for p in trace["phases"] if p["phase"]=="setup" and p["rep"]==rep)
        call = next(p for p in trace["phases"] if p["phase"]=="call" and p["rep"]==rep)
        total = setup["host_ms"] + call["host_ms"]
        parts.append([100 * setup["host_ms"]/total, 100*call["gpu_kernel_ms"]/total,
                      100*(call["host_ms"]-call["gpu_kernel_ms"])/total])
    fractions.append(np.mean(parts,axis=0))
fractions = np.array(fractions)
bottom = np.zeros(4)
for i, label in enumerate(("Input setup / H2D", "GPU kernel bodies", "Call gaps")):
    axes[0].bar(np.arange(4), fractions[:,i], bottom=bottom, color=colors[i], label=label)
    bottom += fractions[:,i]
axes[0].set_xticks(np.arange(4), ["Dense S", "Sparse S", "Dense M", "Sparse M"])
axes[0].set_ylim(0,100)
axes[0].set_ylabel("Share of setup + call (%)")
axes[0].set_title("Host inputs: copies dominate after optimization",fontsize=10)
axes[0].legend(loc="upper center",bbox_to_anchor=(0.5,-0.17),ncol=3,fontsize=7)
r = next(r for r in summary if r["variant"]=="optimized" and r["mode"]=="pattern" and r["preset"]=="S")
values = [r["call_event_ms"], r["graph_call_event_ms"]]
axes[1].bar([0,1], values, color=[palette.framework_color("triton"),palette.darken(palette.framework_color("triton"),2)])
for x,y in enumerate(values): axes[1].text(x,y+0.025,f"{y:.3f} ms",ha="center",fontsize=9)
axes[1].set_xticks([0,1],["Current call", "Graph + fixed\nbuffers"])
axes[1].set_ylim(0,max(values)*1.22)
axes[1].set_ylabel("CUDA-event span (ms)")
axes[1].set_title("Sparse S: graph diagnostic",fontsize=10)
fig.suptitle("SeisSol GPU bottlenecks · RTX 5060 Ti · float64",fontsize=13)
fig.text(0.5,0.018,"Left: Nsight Systems, 3 warm captures; output download excluded. Coverage is not SM utilization.\nRight: untraced, 20 samples after 3 warmups; graph uses fixed device buffers. Kernel code unchanged.",ha="center",fontsize=7)
fig.subplots_adjust(left=0.07,right=0.98,top=0.82,bottom=0.27,wspace=0.34)
style.save(fig,run/"bottlenecks",fixed=True)
print(json.dumps(summary,indent=2))
