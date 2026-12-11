"""Attribute node durations within each NVTX replay and sum physical profiler counters."""
import csv
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import variance

from hpcagent_bench.stats.summary import median_ci

root = Path(__file__).resolve().parent
name = sys.argv[1]
expected = {"_pack": 1, "_stiffness": 36, "_flux": 36}
samples, summary = [], []
for r in (1, 2):
    trace = root / f"{name}-trace-r{r}.sqlite"
    with sqlite3.connect(trace.as_uri() + "?mode=ro", uri=True) as db:
        kernels = db.execute("SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id ORDER BY k.start").fetchall()
        ranges = db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'update-%' ORDER BY start").fetchall()
    assert len(ranges) == 20 and len(kernels) == 20 * sum(expected.values())
    for lo, hi, label in ranges:
        nodes = [(stage, (end-start)/1e6) for start,end,stage in kernels if lo <= start <= end <= hi]
        assert Counter(k for k,t in nodes) == expected
        totals = defaultdict(float)
        for stage, duration in nodes:
            totals[stage] += duration
        samples.append(dict(round=r, update=int(label.split('-')[1]), **totals))
    for stage in expected:
        values = [s[stage] for s in samples if s['round'] == r]
        m,l,h,_ = median_ci(values, drop=False, method="percentile", seed=0, n_resamples=9999)
        summary.append(dict(round=r, stage=stage, median_ms=m, ci95_low_ms=l, ci95_high_ms=h, variance_ms2=variance(values)))

def save(suffix, rows):
    with (root / f"{name}-{suffix}.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

save('trace-samples',samples)
save('stage-times',summary)
for row in summary:
    print(row['round'],row['stage'],round(row['median_ms'],4))
if len(sys.argv)>2 and sys.argv[2]=='trace-only':
    sys.exit(0)
metrics = dict(read_bytes='dram__bytes_op_read.sum',write_bytes='dram__bytes_op_write.sum',
               load_requests='l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum',load_sectors='l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
               ffma='smsp__sass_thread_inst_executed_op_ffma_pred_on.sum', tensor='sm__inst_executed_pipe_tensor.sum')
with (root / f"{name}-counters.csv").open() as f:
    raw = csv.DictReader(line for line in f if line.startswith('"'))
    units = next(raw)
    assert all(units[metrics[key]]=='byte' for key in ('read_bytes','write_bytes'))
    rows = list(raw)
assert Counter(x['Kernel Name'] for x in rows) == expected
counts=[]
for stage in expected:
    group = [row for row in rows if row['Kernel Name']==stage]
    counts.append(dict(stage=stage, nodes=len(group), **{key:sum(int(row[col].replace(',','')) for row in group) for key,col in metrics.items()}))
save('traffic',counts)
for row in counts:
    print(row)
