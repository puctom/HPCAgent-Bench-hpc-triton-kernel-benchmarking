import csv
import hashlib
import json
import sqlite3
import statistics
from pathlib import Path

run = Path(__file__).resolve().parent
variants = json.loads((run / "variants.json").read_text())
conn = sqlite3.connect(f"file:{run / 'ledger.db'}?mode=ro", uri=True)
conn.row_factory = sqlite3.Row
records = [dict(row) for row in conn.execute("select * from measurements order by started_at")]
assert len(records) == 4 * len(variants), "The paired experiment is incomplete."
for row in records:
    assert row["status"] == "ok" and row["validated"] == 1 and not row["failure"], row
    name = row["run"].rsplit("-", 1)[0]
    row["samples"] = [dict(s) for s in conn.execute(
        "select sample_index, host_ms, device_ms from timing_samples where measurement_id=? order by sample_index",
        (row["measurement_id"],),
    )]
    assert len(row["samples"]) == 20
    for key in ("command", "metadata", "sources"):
        row[key] = json.loads(row[key])
    key = next(k for k in row["sources"] if k.endswith("/seissol_tensor_contraction_triton.py"))
    assert row["sources"][key] == hashlib.sha256((run / "sources" / f"{name}.py").read_bytes()).hexdigest()
    assert row["metadata"]["warmup"] == 1
assert len({r["metadata"]["env"]["SLURM_JOB_ID"] for r in records}) == 1
assert len({r["gpu"] for r in records}) == 1
summary = {}
for name in variants:
    assert "22 passed" in (run / f"{name}-tests.log").read_text()
    item = {"description": variants[name], "sha256": hashlib.sha256((run / "sources" / f"{name}.py").read_bytes()).hexdigest()}
    for preset in ("S", "M"):
        selected = [r for r in records if r["run"].rsplit("-", 1)[0] == name and r["preset"] == preset]
        assert len(selected) == 2
        native = [s["device_ms"] for row in selected for s in row["samples"]]
        host = [s["host_ms"] for row in selected for s in row["samples"]]
        item[preset] = {
            "samples": len(native), "native_median_ms": statistics.median(native),
            "host_median_ms": statistics.median(host), "min_ms": min(native), "max_ms": max(native),
            "round_medians_ms": [statistics.median(s["device_ms"] for s in row["samples"]) for row in selected],
        }
    summary[name] = item
csv_rows = []
lines = ["**SeisSol variant comparison**", "",
         "All four versions passed 22 NumPy checks each (88 total) and all 16 framework measurements validated before and after timing.", "",
         "| Variant | S (ms) | M (ms) | S speedup vs current | M speedup vs current |",
         "|---|---:|---:|---:|---:|"]
for name, item in summary.items():
    row = {"variant": name, "sha256": item["sha256"]}
    for preset in ("S", "M"):
        ms = item[preset]["native_median_ms"]
        item[preset]["speedup_vs_current"] = summary["current_fma"][preset]["native_median_ms"] / ms
        item[preset]["speedup_vs_best_dense"] = summary["flux_fma"][preset]["native_median_ms"] / ms
        row[f"{preset}_ms"] = ms
        row[f"{preset}_vs_current"] = item[preset]["speedup_vs_current"]
        row[f"{preset}_vs_best_dense"] = item[preset]["speedup_vs_best_dense"]
    csv_rows.append(row)
    s, m = item["S"], item["M"]
    lines.append(f"| [{name}](sources/{name}.py) | {s['native_median_ms']:.3f} | {m['native_median_ms']:.3f} | {s['speedup_vs_current']:.3f}x | {m['speedup_vs_current']:.3f}x |")
lines += ["", "Baseline for the speedup columns is current_fma, the production version at experiment entry. The previous best dense version is flux_fma; comparisons against it are also retained in JSON and CSV. No candidate has been promoted or combined.", "",
          "RTX 5060 Ti, float64; I/Q shapes (1024,84,9) at S and (32768,84,9) at M. Each cell is the pooled median of 40 retained CUDA-event samples: two rounds of 20, one discarded warmup per measurement, reversed variant order in round two. Both controls and all candidates ran on the same physical GPU in one allocation. Input setup/copies, compilation, and validation precede retained timing. The event bracket covers the whole Triton call, including allocation and synchronization/launch gaps. This is the existing run-framework harness, not a separate timing implementation.", "",
          "The 22 NumPy checks cover float32/float64, contiguous/strided inputs, batches 1/3/17, dense and all-zero coefficients, repeated in-place updates, unchanged input operands, and float64 S/M. Repository tolerances were unchanged (FP64 rtol=1e-9, atol=1e-11; FP32 rtol=1e-3, atol=1e-5). Performance was measured only for float64 S/M, in the host venv, not a final container run.", "",
          "Per-round CUDA-event medians:", "", "| Variant | S round 1 / 2 (ms) | M round 1 / 2 (ms) |", "|---|---:|---:|"]
for name, item in summary.items():
    s, m = item["S"]["round_medians_ms"], item["M"]["round_medians_ms"]
    lines.append(f"| {name} | {s[0]:.3f} / {s[1]:.3f} | {m[0]:.3f} / {m[1]:.3f} |")
lines += ["", "The frozen sources and SHA256 hashes are in sources/ and sources.sha256. Diffs against current_fma are in diffs/. ledger.db contains exact measured sources, commands, metadata, and every raw host/device sample. measurements.json exports those records; comparison.csv and summary.json preserve unrounded statistics. Per-variant test logs and per-round timing logs are retained alongside status.tsv, correctness_test.py, and the executed runner. Recompute this report with python summarize.py after the run completes.", "", "Environment:", "", "```text", (run / "environment.log").read_text().strip(), "```", ""]
if (run / "analysis.md").exists():
    lines.append((run / "analysis.md").read_text())
(run / "report.md").write_text("\n".join(lines))
(run / "measurements.json").write_text(json.dumps(records, indent=2) + "\n")
(run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
with (run / "comparison.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)
print("\n".join(lines[:6 + len(variants)]))
