"""Compare per-cell work and stalls between the Triton and CUDA profiles (warp-level, per column-level)."""
import collections
import csv
import re

RUNS = {  # name: (sass csv, raw csv, columns, levels computed)
    "Triton (1 launch)": ("results/971db41d-persistent_xl_source_sass.csv", "results/4e77db97-persistent_xl_raw.csv", 318400, 76),
    "CUDA plain": ("rcuda/results/cuda_source_sass.csv", "rcuda/results/cuda_raw.csv", 131072, 123),
    "CUDA k-caching": ("rcuda/results/cuda-k-caching_source_sass.csv", "rcuda/results/cuda-k-caching_raw.csv", 131072, 123),
}
FP64 = {"DFMA", "DMUL", "DADD", "DSETP", "DMNMX"}


def op(s):
    s = re.sub(r"^@!?U?P[T0-9]+\s+", "", s.strip())
    return s.split()[0] if s else ""


out = {}
for name, (sass, raw, cols, levels) in RUNS.items():
    rows = list(csv.reader(open(sass)))
    hdr = rows[1]
    data = [r for r in rows[2:] if len(r) > 10 and re.match(r"0x[0-9a-f]+$", r[0])]
    ix = {h: i for i, h in enumerate(hdr)}
    c = collections.Counter()
    thr = collections.Counter()
    for r in data:
        o = op(r[1]); b = o.split(".")[0]
        n = float(r[ix["Instructions Executed"]] or 0)
        c["all"] += n
        c["nop"] += n if b == "NOP" else 0
        c["fp64"] += n if b in FP64 else 0
        c["call"] += n if b == "CALL" else 0
        c["local"] += n if b in ("LDL", "STL") else 0
        c["global"] += n if b in ("LDG", "STG") else 0
        c["branch"] += n if b in ("BRA", "BSSY", "BSYNC") else 0
        thr["fp64"] += float(r[ix["Predicated-On Thread Instructions Executed"]] or 0) if b in FP64 else 0
    rv = list(csv.reader(open(raw)))
    v = dict(zip(rv[0], rv[2]))
    cells = cols * levels                      # column-levels
    wcells = cells / 32                        # warp-levels (32 columns per warp)
    g = lambda k: float(v.get(k, "nan").replace(",", "") or "nan")
    out[name] = {
        "time per column-level, profiled (ns)": g("gpu__time_duration.sum") * (1e6 if rv[1][rv[0].index("gpu__time_duration.sum")] == "ms" else 1) / cells,
        "warp instructions per warp-level": c["all"] / wcells,
        "  of which NOPs": c["nop"] / wcells,
        "  of which FP64": c["fp64"] / wcells,
        "  of which local (stack/spill) loads+stores": c["local"] / wcells,
        "  of which branches": c["branch"] / wcells,
        "division slow-path calls per warp-level": c["call"] / wcells,
        "FP64 lanes active per FP64 instruction (of 32)": thr["fp64"] / max(c["fp64"], 1),
        "warps per SM (achieved)": g("sm__warps_active.avg.per_cycle_active"),
        "cycles between a warp's instructions": g("smsp__average_warp_latency_per_inst_issued.ratio"),
        "  short scoreboard": g("smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"),
        "  fixed latency (wait)": g("smsp__average_warps_issue_stalled_wait_per_issue_active.ratio"),
        "  long scoreboard (memory)": g("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"),
        "  math pipe throttle": g("smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio"),
        "  branch resolving": g("smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio"),
        "  no instruction": g("smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio"),
        "FP64 pipe busy (%)": g("sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active"),
        "DRAM busy (%)": g("dram__cycles_active.avg.pct_of_peak_sustained_elapsed"),
    }
names = list(out)
print(f"{'':48s}" + "".join(f"{n:>20s}" for n in names))
for k in out[names[0]]:
    print(f"{k:48s}" + "".join(f"{out[n][k]:20.2f}" for n in names))
