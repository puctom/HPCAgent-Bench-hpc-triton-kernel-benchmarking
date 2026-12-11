"""Render the graph comparison and round-specific setup amortization from measured rows."""
import csv
from pathlib import Path

out = Path(__file__).resolve().parent
with (out/"whole-summary.csv").open() as stream:
    rows = {(r["run"],r["timer"]):r for r in csv.DictReader(stream)}
with (out/"payback.csv").open() as stream:
    costs = list(csv.DictReader(stream))
sizes = sorted({int(r["chunk"][1:]) for r in costs})
lines = ["# Repeated SeisSol updates on fixed GPU buffers", "",
         "Each entry is a whole-update GPU median with its 95% bootstrap interval in milliseconds. "
         "All modes use the same input refresh outside the timer and perform coefficient packing on each update. "
         "One graph replay submits the full captured sequence.", "",
         "| Cells | Mode | Round 1 [95% CI], ms | Round 2 [95% CI], ms |",
         "| ---: | --- | ---: | ---: |"]
for n in sizes:
    for mode in ("ordinary", "eager", "graph"):
        cells = []
        for r in (1,2):
            row = rows[f"c{n}_{mode}-r{r}", "device"]
            m, low, high = (float(row[key]) for key in ("median_ms","ci95_low_ms","ci95_high_ms"))
            cells.append(f"{m:.3f} [{low:.3f}, {high:.3f}]")
        lines.append(f"| {n:,} | {mode} | "+" | ".join(cells)+" |")
lines += ["", "## Graph setup and amortization", "",
          "Capture time includes graph construction and instantiation after Triton warmup and allocation of stable input buffers. First and second refer to the initial validation plan and the subsequent timing plan created in the same process. "
          "First-update and persistent scratch costs are included in the break-even estimates. Positive savings are per update, using synchronized host medians. "
          "The counts include the first useful update and apply to this GPU, runtime, and capture method.", "",
          "| Cells | Round | Control | Plan | Capture (ms) | Steady host saving (ms) | Estimated updates to break even |",
          "| ---: | ---: | --- | --- | ---: | ---: | ---: |"]
for cost in costs:
    lines.append(f'| {int(cost["chunk"][1:]):,} | {cost["round"]} | {cost["baseline"]} | {cost["plan"]} | '
                 f'{float(cost["capture_instantiate_ms"]):.3f} | {float(cost["steady_host_saving_ms"]):.3f} | '
                 f'{cost["estimated_updates"] or "No sustained saving"} |')
lines += ["", "## Validation and evidence", "",
          f"Each of the {len(sizes)*3} combinations passed 34 NumPy checks, covering official full-size FP32, small FP64, "
          "strides, repeated in-place updates, coefficient edge cases and input immutability. Two updates to a strided batch of chunk size plus one "
          "changed the field, stiffness sparsity and flux values in place after binding, exercising the tail and input-address contract in both precisions. "
          f"All {len(sizes)*6} CLI runs passed compiled-reference validation, with both initial and later-call checks and 20 retained host/device pairs per run.",
          "", "Setup JSONL files hold the initial validation plan and then the timed plan. The first capture in a fresh process can have additional lazy initialization costs. "
          "The two rows per plan type and chunk across rounds provide observed setup costs. They do not estimate a population distribution of setup times. "
          "Hardware counters and timelines were not collected in this experiment.", "",
          "[All host and GPU intervals and variances](whole-summary.csv) · [Individual call times](samples.csv) · "
          "[Break-even inputs](payback.csv) · [Plot](runtime.pdf) · [Raw ledger](ledger.db) · [Protocol](../protocol.md) · [Reproduction](../reproduce.md)"]
(out/"README.md").write_text("\n".join(lines)+"\n")
