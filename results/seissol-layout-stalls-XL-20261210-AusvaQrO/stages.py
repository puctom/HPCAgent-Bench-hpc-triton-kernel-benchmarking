"""Aggregate full-update traffic and traces separately from sampled scheduler diagnostics."""
import csv
import statistics
from pathlib import Path
from collections import defaultdict

root = Path(__file__).resolve().parent
arms = ("original", "sparseflux", "tiledscratch", "columnruns")

def raw(path):
    with path.open() as f:
        reader = csv.DictReader(line for line in f if line.startswith('"'))
        units = next(reader)
        return units, list(reader)

def save(name, records):
    with (root / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def number(s):
    return float(s.replace(",", ""))

traffic, scheduler = [], []
scheduler_metrics = {
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "dram_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_pct": "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
    "l2_pct": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "issue_active_pct": "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "eligible_warps": "smsp__warps_eligible.avg.per_cycle_active",
    "active_warps": "smsp__warps_active.avg.per_cycle_active",
    "long_scoreboard": "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
    "short_scoreboard": "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
    "lg_throttle": "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
    "wait": "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
    "math_throttle": "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio"
}
for arm in arms:
    units, rows = raw(root / f"{arm}-traffic.csv")
    with (root / f"{arm}-stages.csv").open() as f:
        lines = list(f)
    times = {r["Name"]:float(r["Total Time (ns)"])/1e6 for r in csv.DictReader(lines[next(i for i,s in enumerate(lines) if s.startswith("Time (%)")):])}
    stage_work = defaultdict(list)
    for r in rows:
        stage_work[r["Kernel Name"]].append(r)
    for stage, group in stage_work.items():
        def total(metric):
            return sum(number(r[metric]) for r in group)
        reads = total("dram__bytes_op_read.sum")
        writes = total("dram__bytes_op_write.sum")
        traffic.append(dict(arm=arm, stage=stage, launches=len(group), trace_ms=times[stage],
                            dram_read_bytes=reads, dram_written_bytes=writes,
                            approximate_GBs=(reads+writes)/times[stage]/1e6,
                            load_sectors=total("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"),
                            store_sectors=total("l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum")))
    units, rows = raw(root / f"{arm}-raw.csv")
    for stage in ("_stiffness","_flux"):
        group = [r for r in rows if r["Kernel Name"] == stage]
        assert len(group) == (1 if arm == "original" else 2), (arm,stage,len(group))
        record = dict(arm=arm, stage=stage, profiled_instances=len(group))
        for key, metric in scheduler_metrics.items():
            if key == "dram_pct" and metric not in units:
                metric = "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"
            if key == "l1_pct" and metric not in units:
                # The dense report provides percent of peak during active cycles only.
                record[key] = ""
                continue
            if metric in units and all(r[metric] not in ("n/a","N/A","") for r in group):
                record[key] = statistics.mean(number(r[metric]) for r in group)
            else:
                record[key] = ""
        scheduler.append(record)
save("stage-traffic.csv", traffic)
save("stage-scheduler.csv", scheduler)
