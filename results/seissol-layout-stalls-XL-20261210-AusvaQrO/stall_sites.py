"""Extract the instruction addresses with the most non-issued long-scoreboard samples."""
import csv
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
summary = []
for path in sorted(root.glob("*-sass.csv")):
    group = defaultdict(lambda: defaultdict(int))
    with path.open() as f:
        for r in csv.reader(f):
            if len(r) < 2:
                continue
            if r[0] == "Kernel Name":
                stage = r[1]
            elif r[0] == "Address":
                fields = r
            elif r[0].startswith("0x"):
                row = dict(zip(fields, r))
                source = row["Source"].strip()
                for measure in ("stall_long_sb (Not Issued)", "Warp Stall Sampling (Not-issued Samples)"):
                    value = row[measure].replace(",", "").strip()
                    if value.isdigit():
                        group[(stage, measure)][(r[0], source)] += int(value)
    for (stage, metric), counts in group.items():
        if metric.startswith("Warp"):
            continue
        total = sum(counts.values())
        nonissue = sum(group[stage,"Warp Stall Sampling (Not-issued Samples)"].values())
        for (address, instruction), count in sorted(counts.items(), key=lambda kv: -kv[1])[:6]:
            summary.append(dict(variant=path.name.split("-")[0], stage=stage, address=address,
                                instruction=instruction, stalled_samples=count,
                                stage_long_scoreboard_samples=total, stage_nonissue_samples=nonissue))
if summary:
    with (root / "stall-sites.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
