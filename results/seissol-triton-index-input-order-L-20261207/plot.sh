#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
variant=$2
extra=${4:-}
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$out/tree" PYTHONDONTWRITEBYTECODE=1

# Give the variants distinct series names in a copy of the timing database.
python - "$out" "$variant" "$extra" <<'PY'
import sqlite3
import sys
from pathlib import Path

out, variant, extra = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
names = ("control", variant, extra) if extra else ("control", variant)
labels = {
    f"{name}-L-{round_id}": f"triton_{name}"
    for name in names for round_id in ("r1", "r2")
}
with sqlite3.connect((out / "canon.db").as_uri() + "?mode=ro", uri=True) as canon:
    rows = canon.execute("SELECT run, column, kernel, preset, datatype, validated, status FROM canon")
    assert {run: (column, kernel, preset, dtype, valid, status)
            for run, column, kernel, preset, dtype, valid, status in rows} == {
        run: ("triton", "seissol_tensor_contraction", "L", "float32", 1, "ok") for run in labels
    }
    with sqlite3.connect(out / "plot-canon.db") as plot_db:
        canon.backup(plot_db)
        plot_db.executemany('UPDATE canon SET "column" = ? WHERE run = ?',
                            ((alias, run) for run, alias in labels.items()))
PY

for round in r1 r2; do
    columns="triton_control,triton_$variant"
    extra_options=()
    if [[ -n "$extra" ]]; then
        columns="$columns,triton_$extra"
        extra_options=(--canon-run "$extra-L-$round" --series-label "triton_$extra=$5")
    fi
    hpcagent-bench plot kernel-speedups --canon-db "$out/plot-canon.db" \
        --canon-run "control-L-$round" --canon-run "$variant-L-$round" \
        --baseline triton_control --canon-columns "$columns" "${extra_options[@]}" \
        --series-label "triton_control=Tiled scratch" --series-label "triton_$variant=$3" \
        --title "SeisSol at L on one RTX 5060 Ti (FP32, $round)" --out "$out/speedup-$round.pdf"
done
hpcagent-bench compare --canon-db "$out/plot-canon.db" \
    --pair "triton_control:triton_$variant" --out "$out/comparison"
