"""Aggregate the per-instruction profile by kernel section (from the generated kernel's section comments)."""
import collections
import csv
import sys

BY_LINE = sys.argv[1]
SECTIONS = [  # (first line, name) in the generated persistent kernel; a section runs to the next start
    (1, "Tile loop and setup"), (250, "Prologue: first guesses, tidy"), (343, "Prologue: saturation fields"),
    (389, "Level start: loads, matrices"), (533, "Small cloud evaporates"), (542, "Ice supersaturation"),
    (576, "Convective detrainment"), (592, "Subsidence"), (629, "Erosion"), (644, "Saturation change"),
    (669, "Evaporation / condensation"), (699, "New cloud"), (726, "Deposition (WBF)"), (753, "Sedimentation"),
    (769, "Precipitation cover"), (782, "Snow autoconversion"), (791, "Warm rain (KK)"), (810, "Riming"),
    (818, "Melting"), (839, "Freezing of rain"), (856, "Homogeneous freezing"), (862, "Rain evaporation"),
    (897, "Snow evaporation"), (919, "Small precipitation evaporates"), (928, "Cloud cover"),
    (933, "Sink limiter"), (1694, "Implicit 5x5 solve"), (1822, "Debug probe"), (1842, "Tendencies"),
    (1883, "Flux diagnostics"),
]
FP64 = ("DFMA", "DMUL", "DADD", "DSETP", "DMNMX", "DMMA")


DIV_SLOW, SQRT_SLOW = 0x5A7D0, 0x5B0D0  # the two math subroutines at the end of the kernel (from nvdisasm)


def section(line, off=0):
    if off >= SQRT_SLOW:
        return "FP64 sqrt slow path"
    if off >= DIV_SLOW:
        return "FP64 division slow path"
    name = SECTIONS[0][1]
    for start, n in SECTIONS:
        if line >= start:
            name = n
    return name


agg = collections.defaultdict(collections.Counter)
for r in csv.DictReader(open(BY_LINE)):
    s = section(int(r["caller"]), int(r["off"]))
    op = r["op"].split(".")[0]
    inst, smp = float(r["inst"]), float(r["samples"])
    a = agg[s]
    a["samples"] += smp
    a["inst"] += inst
    a["nop"] += inst if op == "NOP" else 0
    a["fp64"] += inst if op in FP64 or (op == "MUFU" and "64" in r["op"]) else 0
    a["static"] += 1
    for k in ("stall_short_sb", "stall_wait", "stall_long_sb"):
        a[k] += float(r[k])
T = collections.Counter()
for a in agg.values():
    T.update(a)
rows = []
for name in [n for _, n in SECTIONS] + ["FP64 division slow path", "FP64 sqrt slow path"]:
    a = agg.get(name)
    if not a:
        continue
    rows.append({
        "section": name, "time_pct": round(100 * a["samples"] / T["samples"], 2),
        "fp64_pct": round(100 * a["fp64"] / T["fp64"], 2), "inst_pct": round(100 * a["inst"] / T["inst"], 2),
        "nop_share_in_section": round(100 * a["nop"] / max(a["inst"], 1), 1), "sass_lines": a["static"],
    })
w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
w.writeheader()
w.writerows(rows)
print(f"# totals: {T['inst']:.4g} warp instructions, {T['fp64']:.4g} FP64, {T['nop']:.4g} NOP, "
      f"{T['samples']:.4g} samples", file=sys.stderr)
