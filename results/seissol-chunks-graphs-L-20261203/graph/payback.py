"""Match synchronized setup records to same-round host medians without pooling rounds."""
import csv
import json
import math
from pathlib import Path

out = Path(__file__).resolve().parent
with (out / "whole-summary.csv").open() as stream:
    medians = {r["run"]: float(r["median_ms"]) for r in csv.DictReader(stream) if r["timer"] == "host"}


def plans(label):
    records = [json.loads(s) for s in (out / f"{label}-setup.jsonl").read_text().splitlines()]
    assert len(records) == 2 and all(row["mode"] == label.split("_")[1].split("-")[0] for row in records)
    return records


rows = []
for source in sorted((out / "sources").glob("*_graph.py")):
    chunk = source.stem.split("_")[0]
    for r in (1, 2):
        graph = f"{chunk}_graph-r{r}"
        for comparator in ("ordinary", "eager"):
            control = f"{chunk}_{comparator}-r{r}"
            savings = medians[control] - medians[graph]
            for phase, gs, cs in zip(("first", "second"), plans(graph), plans(control), strict=True):
                # Prebuilt resident inputs and warmed Triton on both sides. Count the first bound
                # execution as the first useful update, then charge steady medians from update 2.
                extra = (gs["capture_instantiate_ms"] + gs["scratch_ms"] - cs.get("scratch_ms", 0)
                         + gs["first_bound_call_ms"] - cs["first_bound_call_ms"])
                count = (1 + max(0, math.ceil(extra / savings))) if savings > 0 else None
                rows.append((chunk, r, comparator, phase, gs["capture_instantiate_ms"], gs["first_bound_call_ms"],
                             cs["first_bound_call_ms"], extra, savings, count))
with (out / "payback.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(("chunk", "round", "baseline", "plan", "capture_instantiate_ms", "graph_first_update_ms",
                     "baseline_first_update_ms", "extra_through_first_update_ms", "steady_host_saving_ms", "estimated_updates"))
    writer.writerows(rows)
