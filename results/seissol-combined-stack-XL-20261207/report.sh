#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
out=$(cd "$(dirname "$0")" && pwd)
export PATH="$repo/.venv/bin:$PATH" PYTHONPATH="$out/tree" PYTHONDONTWRITEBYTECODE=1

# Plot the variants as distinct series while preserving the recorded canon table.
python - "$out" <<'PY'
import sqlite3
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
labels = {f"{name}-XL-{round_id}": f"triton_{name}"
          for name in ("original", "winner", "tiled", "combined") for round_id in ("r1", "r2")}
with sqlite3.connect((out / "canon.db").as_uri() + "?mode=ro", uri=True) as canon:
    rows = canon.execute("SELECT run, column, kernel, preset, datatype, validated, status FROM canon")
    assert dict((run, (column, kernel, preset, dtype, valid, status))
                for run, column, kernel, preset, dtype, valid, status in rows) == {
        run: ("triton", "seissol_tensor_contraction", "XL", "float32", 1, "ok") for run in labels
    }
    with sqlite3.connect(out / "plot-canon.db") as plot_db:
        canon.backup(plot_db)
        plot_db.executemany('UPDATE canon SET "column" = ? WHERE run = ?', ((alias, run) for run, alias in labels.items()))
PY

for round in r1 r2; do
    hpcagent-bench plot kernel-speedups --canon-db "$out/plot-canon.db" \
        --canon-run "original-XL-$round" --canon-run "winner-XL-$round" \
        --canon-run "tiled-XL-$round" --canon-run "combined-XL-$round" \
        --baseline triton_original --canon-columns triton_original,triton_winner,triton_tiled,triton_combined \
        --series-label "triton_original=Original Triton" --series-label "triton_winner=Previous XL winner" \
        --series-label "triton_tiled=With tiled scratch" --series-label "triton_combined=With tiled scratch and column runs" \
        --title "SeisSol at XL on one RTX 5060 Ti (FP32, $round)" --out "$out/speedup-$round.pdf"
done
hpcagent-bench compare --canon-db "$out/plot-canon.db" \
    --pair triton_original:triton_combined --out "$out/comparison"
