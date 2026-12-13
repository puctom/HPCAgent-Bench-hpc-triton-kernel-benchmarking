"""Collect the CUDA dwarf kernel timings into a CSV and print medians per variant and NPROMA.

The kernel time is the per-thread line (ending in "@ core#"): the driver times the launch plus synchronisation.
The TOTAL line also includes copying the arrays to and from the GPU, so it is not used.

ns per column-level uses the levels the scheme actually computes: KLEV - NCLDTOP + 1 = 137 - 15 + 1 = 123 here
(the Triton runs: 90 - 15 + 1 = 76).
"""
import collections
import csv
import pathlib
import re
import statistics
import sys

out = pathlib.Path(sys.argv[1])
rows = []
for f in sorted(out.glob("*_n*_r*.txt")):
    m = re.match(r"(.+)_n(\d+)_r(\d+)\.txt", f.name)
    total = [line for line in f.read_text().splitlines() if "@ core" in line]
    if not m or not total:
        print(f"no timing in {f.name}")
        continue
    nums = [int(x) for x in re.findall(r"-?\d+", total[-1].split(":")[1])]
    ngptot = int(re.findall(r"\d+", total[-1])[1])
    rows.append({"variant": m.group(1), "nproma": int(m.group(2)), "rep": int(m.group(3)), "ngptot": ngptot,
                 "time_ms": nums[0], "ns_per_column_level": round(nums[0] * 1e6 / (ngptot * 123), 2)})
with open(out.parent / "cuda_timings.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
groups = collections.defaultdict(list)
for r in rows:
    groups[(r["variant"], r["nproma"])].append(r)
print(f"{'variant':16s} {'nproma':>6s} {'median ms':>10s} {'ns/col-level':>13s}  runs")
for (v, n), rs in sorted(groups.items()):
    med = statistics.median(r["time_ms"] for r in rs)
    print(f"{v:16s} {n:6d} {med:10.0f} {med * 1e6 / (rs[0]['ngptot'] * 123):13.2f}  {len(rs)}")
