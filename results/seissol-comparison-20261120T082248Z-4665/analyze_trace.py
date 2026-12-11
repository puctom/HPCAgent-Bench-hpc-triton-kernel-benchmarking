import csv
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

run = Path(__file__).resolve().parent

def union_ns(events, low, high):
    spans = sorted((max(e["start"], low), min(e["end"], high)) for e in events if e["start"] < high and e["end"] > low)
    total = 0
    stop = low
    for start, end in spans:
        total += max(0, end - max(start, stop))
        stop = max(stop, end)
    return total

assert union_ns([{"start": 0, "end": 5}, {"start": 3, "end": 8}], 0, 10) == 8
assert union_ns([{"start": 0, "end": 5}, {"start": 3, "end": 8}], 2, 6) == 4
traces = []
phase_rows = []
for path in sorted(run.glob("*.sqlite")):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    strings = dict(conn.execute("select id,value from StringIds"))
    kernels = [dict(r) for r in conn.execute("select * from CUPTI_ACTIVITY_KIND_KERNEL")]
    copies = [dict(r) for r in conn.execute("select * from CUPTI_ACTIVITY_KIND_MEMCPY")]
    apis = [dict(r) for r in conn.execute("select * from CUPTI_ACTIVITY_KIND_RUNTIME")]
    ranges = [dict(r) for r in conn.execute("select * from NVTX_EVENTS where text is not null and end is not null order by start")]
    record = {"file": path.name, "calls": [], "phases": []}
    for r in ranges:
        parts = r["text"].split("|")
        if len(parts) != 5:
            continue
        phase, variant, mode, preset, rep = parts
        start, end = r["start"], r["end"]
        selected = [k for k in kernels if k["start"] >= start and k["end"] <= end]
        moved = [m for m in copies if m["start"] >= start and m["end"] <= end]
        api = [a for a in apis if a["start"] >= start and a["end"] <= end]
        launches = [a for a in api if "LaunchKernel" in strings[a["nameId"]]]
        syncs = [a for a in api if "Synchronize" in strings[a["nameId"]]]
        duration = end - start
        kernel_ns = union_ns(kernels, start, end)
        busy_ns = union_ns(kernels + copies, start, end)
        entry = {"trace": path.stem, "phase": phase, "variant": variant, "mode": mode, "preset": preset,
                 "rep": int(rep), "host_ms": duration / 1e6, "gpu_kernel_ms": kernel_ns / 1e6,
                 "gpu_copy_ms": union_ns(copies, start, end) / 1e6,
                 "gpu_timeline_idle_pct": 100 * (1 - busy_ns / duration),
                 "kernel_count": len(selected), "copy_count": len(moved),
                 "copy_bytes": sum(m["bytes"] for m in moved),
                 "launch_api_count": len(launches), "launch_api_us": sum(a["end"]-a["start"] for a in launches)/1e3,
                 "sync_api_ms": sum(a["end"]-a["start"] for a in syncs)/1e6}
        phase_rows.append(entry)
        record["phases"].append(entry)
        if phase == "call":
            by_name = defaultdict(list)
            for k in selected:
                by_name[strings[k["shortName"]]].append((k["end"] - k["start"]) / 1e6)
            record["calls"].append({**entry, "kernel_ms": dict(by_name),
                "launches": [{"name": strings[k["shortName"]], "registers": k["registersPerThread"],
                              "grid": [k["gridX"],k["gridY"],k["gridZ"]],
                              "block": [k["blockX"],k["blockY"],k["blockZ"]]} for k in selected]})
    traces.append(record)
(run / "trace-analysis.json").write_text(json.dumps(traces, indent=2) + "\n")
with (run / "trace-phases.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(phase_rows[0]))
    writer.writeheader()
    writer.writerows(phase_rows)
for record in traces:
    print(record["file"])
    for phase in ("setup", "call", "download"):
        rows = [r for r in record["phases"] if r["phase"] == phase]
        print(phase, {key: round(statistics.median(r[key] for r in rows), 5) for key in
                     ("host_ms", "gpu_kernel_ms", "gpu_copy_ms", "gpu_timeline_idle_pct", "kernel_count", "launch_api_us")})
