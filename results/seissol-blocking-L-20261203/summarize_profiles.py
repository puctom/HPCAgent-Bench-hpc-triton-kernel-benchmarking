"""Check archived run identities and collect per-stage counters alongside isolated timings."""
import csv
import hashlib
import json
import sqlite3
import statistics
from collections import Counter
import sys
from pathlib import Path

from hpcagent_bench.stats.summary import median_ci

out = Path(sys.argv[1]).resolve()
names = ("control", "rows2", "chunk1024", "chunk2048")
counters = {
    "profile_gpu_ms": "gpu__time_duration.sum",
    "read_MiB": "dram__bytes_op_read.sum",
    "written_MiB": "dram__bytes_op_write.sum",
    "dram_percent": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_percent": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "tensor": "sm__inst_executed_pipe_tensor.sum",
    "ffma": "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "fmul": "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "fadd": "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "load_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "load_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "store_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
    "store_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
}
rows = []
with sqlite3.connect(f"{(out / 'ledger.db').as_uri()}?mode=ro&immutable=1", uri=True) as conn:
    measured = conn.execute("SELECT run, status, validated, sources FROM measurements").fetchall()
assert {r[0] for r in measured} == {f"{name}-r{i}" for name in names for i in (1, 2)}
for label, status, valid, sources in measured:
    variant = label.split("-")[0]
    digest = hashlib.sha256((out / "sources" / f"{variant}.py").read_bytes()).hexdigest()
    matches = [v for k, v in json.loads(sources).items() if k.endswith("/seissol_tensor_contraction_triton.py")]
    assert (status, valid, matches) == ("ok", 1, [digest])
for name in names:
    checks = json.loads((out / f"{name}-checks.json").read_text())
    assert len(checks) == 30 and all(row["passed"] for row in checks)
    assert any(row["batch"] == 90762 and row["dtype"] == "float32" for row in checks)
    stage_path = out / name / "stages.json"
    timed = list(json.loads(stage_path.read_text()).items()) if stage_path.exists() else []
    with (out / f"{name}-counters.csv").open() as stream:
        raw = csv.DictReader(line for line in stream if line.startswith('"'))
        units = next(raw)
        assert all(units[counters[k]] == "byte" for k in ("read_MiB", "written_MiB"))
        time_factor = {"ns": 1e-6, "us": 1e-3, "ms": 1.0}[units[counters["profile_gpu_ms"]]]
        launches = list(raw)
    expected = {
        "control": {"_pack": 1, "_stiffness": 1, "_flux": 1},
        "rows2": {"_pack": 1, "_pack_pairs": 1, "_stiffness": 1, "_stiffness_pairs": 1, "_flux": 1},
        "chunk1024": {"_pack": 1, "_stiffness": 89, "_flux": 89},
        "chunk2048": {"_pack": 1, "_stiffness": 45, "_flux": 45},
    }
    assert Counter(r["Kernel Name"] for r in launches) == expected[name]
    for index, metrics in enumerate(launches):
        stage = metrics["Kernel Name"]
        row = dict(variant=name, launch=index, stage=stage)
        for idx in (1, 2):
            for stat in ("median_ms", "CI_low_ms", "CI_high_ms", "variance_ms2"):
                row[f"r{idx}_{stat}"] = None
        for key in ("registers", "spills", "shared_bytes"):
            row[key] = None
        if timed:
            label, timing = timed[index]
            assert label == f"{index}{stage}"
            for idx, series in enumerate(timing["samples"], 1):
                samples = series["native"]
                assert len(samples) == 20
                med, low, high, _ = median_ci(samples, drop=False, method="percentile", seed=0, n_resamples=9999)
                row.update({f"r{idx}_median_ms": med, f"r{idx}_CI_low_ms": low,
                            f"r{idx}_CI_high_ms": high, f"r{idx}_variance_ms2": statistics.variance(samples)})
            for key in ("registers", "spills", "shared_bytes"):
                row[key] = timing[key]
        for key, measurement in counters.items():
            value = float(metrics[measurement].replace(",", ""))
            if key.endswith("MiB"):
                value /= 2**20
            elif key == "profile_gpu_ms":
                value *= time_factor
            row[key] = value
        rows.append(row)
with (out / "profile-summary.csv").open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

# Report physical traffic across all launches of one warmed, profiled whole call.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hpcagent_bench.stats import style

style.apply()
fig, ax = plt.subplots(figsize=(8.8, 4.5))
display = ["Version 3 control", "Two stiffness rows", "Chunks of 1,024 cells", "Chunks of 2,048 cells"]
for i, (name, label) in enumerate(zip(names, display, strict=True)):
    stages = [r for r in rows if r["variant"] == name]
    read = sum(r["read_MiB"] for r in stages) / 1024
    written = sum(r["written_MiB"] for r in stages) / 1024
    y = len(names) - i - 1
    ax.barh(y, read, color="#174b74", height=0.55, label="Read" if i == 0 else None)
    ax.barh(y, written, left=read, color="#d38a43", height=0.55, label="Written" if i == 0 else None)
    ax.annotate(f"{read+written:.2f}", (read+written,y), xytext=(5,0), textcoords="offset points", va="center", fontsize=10)
ax.set_yticks(range(len(names)), display[::-1])
ax.set_xlabel("Physical DRAM traffic per update (GiB)")
ax.set_title("SeisSol · FP32 · 90,762 elements", loc="left")
ax.margins(x=.12)
ax.legend(loc="upper center", bbox_to_anchor=(.5,-.18), ncol=2, frameon=False, fontsize=10)
fig.tight_layout()
for suffix in ("pdf","png"):
    fig.savefig(out/f"memory.{suffix}",dpi=210,bbox_inches="tight")
