#!/usr/bin/env bash
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
out=$(cd "${1:-$(dirname "$0")}" && pwd)
export PATH="$repo/.venv/bin:$PATH" PYTHONPATH="$out/tree" PYTHONDONTWRITEBYTECODE=1
baseline=triton_scalar
pairs=(--pair triton_densegemm:triton_blockgemm --pair triton_unrolled:triton_rolled
       --pair triton_scalar:triton_shortrows --pair triton_scalar:triton_hybrid)
if [[ -e "$out/sources/fixedrun.py" ]]; then
    baseline=triton_fixedrun
    pairs=(--pair triton_fixedrun:triton_dynamicrun)
fi

# The CLI needs one series name per variant. Alias records in a separate canon file.
python - "$out" <<'PY'
import sqlite3
import sys
from pathlib import Path

out = Path(sys.argv[1])
with sqlite3.connect((out / "canon.db").as_uri() + "?mode=ro", uri=True) as canon:
    runs = canon.execute(
        'SELECT run FROM canon WHERE "column" = ? AND kernel = ? AND preset = ? '
        'AND datatype = ? AND validated = 1 AND status = ?',
        ("triton", "seissol_tensor_contraction", "L", "float32", "ok"),
    ).fetchall()
    with sqlite3.connect(out / "plot-canon.db") as plot_db:
        canon.backup(plot_db)
        plot_db.executemany('UPDATE canon SET "column" = ? WHERE run = ?',
                            [("triton_" + run.split("-")[0], run) for (run,) in runs])
PY

for round in r1 r2; do
    run_flags=()
    series=()
    while IFS=, read -r run status valid samples; do
        if [[ "$run" == *-L-"$round" && "$status" == ok && "$valid" == 1 ]]; then
            variant=${run%-L-*}
            run_flags+=(--canon-run "$run")
            series+=("triton_$variant")
        fi
    done < "$out/status.csv"
    columns=$(IFS=,; echo "${series[*]}")
    hpcagent-bench plot kernel-speedups --canon-db "$out/plot-canon.db" \
        "${run_flags[@]}" --baseline "$baseline" --canon-columns "$columns" \
        --series-label "triton_scalar=Sparse FP32" --series-label "triton_shortrows=Short-row specialization" \
        --series-label "triton_unrolled=Unrolled column runs" --series-label "triton_rolled=Rolled column runs" \
        --series-label "triton_densegemm=Dense compensated GEMM" --series-label "triton_blockgemm=Block-sparse compensated GEMM" \
        --series-label "triton_hybrid=Hybrid stiffness" \
        --series-label "triton_fixedrun=Fixed unroll" --series-label "triton_dynamicrun=Runtime-bound loop" \
        --title "SeisSol stiffness experiments at L (FP32, $round)" --out "$out/speedup-$round.pdf"
done
hpcagent-bench compare --canon-db "$out/plot-canon.db" --out "$out/comparison" \
    "${pairs[@]}"
