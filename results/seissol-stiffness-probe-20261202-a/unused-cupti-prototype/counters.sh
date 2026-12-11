#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?scheduled GPU allocation required}"
out=$1
repo=$SLURM_SUBMIT_DIR
cd "$out/tree"
export PATH="$repo/.venv/bin:$PATH" PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 NUMBA_NUM_THREADS=3 NUMBA_CACHE_DIR="$out/numba-cache"
tools=$(dirname "$2")
cuda_root="$repo/.venv/lib/python3.12/site-packages/nvidia/cu13"
export LD_LIBRARY_PATH="$cuda_root/lib:${LD_LIBRARY_PATH:-}"
dest="$out/counters-$SLURM_JOB_ID"
mkdir "$dest"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$dest/device.csv"
cp "$tools"/{counter.cpp,probe.py,counters.sh} "$dest/"
g++ -std=c++17 -O2 -shared -fPIC -I"$cuda_root/include" "$dest/counter.cpp" \
    -L"$cuda_root/lib" -l:libcupti.so.13 -lcuda -o "$dest/counter.so"
export STIFFNESS_COUNTER_LIB="$dest/counter.so"
sibling=$(cat "$out/sibling.txt")
status=0
for name in scalar sparse ieee compensated tf32; do
    [[ -f "$out/$name.valid" && -f "$out/$name-stage-1.json" ]] || continue
    cp "$out/sources/$name.py" "$sibling"
    python "$dest/probe.py" "$out" "$name" cupti > "$dest/$name.csv" 2> "$dest/$name.err" || status=1
done
exit "$status"
