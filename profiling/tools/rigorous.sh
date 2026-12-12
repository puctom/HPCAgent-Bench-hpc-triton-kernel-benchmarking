#!/usr/bin/env bash
# Repeated measurements for run-to-run variation (Hoefler & Belli, SC'15): every measurement in its own process,
# WARMUP calls (timed, discarded; the first includes Triton's JIT / cache load) then CALLS calls timed with CUDA
# events, fresh input copies before every call outside the timed region. Plus the GPU's clocks, performance state and
# temperature before and after, and the software versions.
#
# Each entry of RUNS is <kernel>:<version>:<preset>[:<processes>] (default 1 process). Process i writes to
# profiling/<kernel>/rigorous/run<i>/, so with mixed counts run1/ holds every entry and run2/, run3/ only the repeated
# ones. Version "ref_cusparse" runs the library reference profiling/tools/reference_cusparse_<kernel>.py instead of a
# Triton version (same WARMUP / CALLS).
#   profile_kernel.py --warmup $WARMUP --calls $CALLS   -> run<i>/<version>_<preset>.{json,md}
#   environment -> profiling/<kernel>/rigorous/environment_{before,after}.txt (of the first entry's kernel)
#
# Usage, from the repo root, inside one GPU job (the minife set: every version once, v7, v8 and cuSPARSE 3 times):
#   RUNS="minife:v0:XL ... minife:v6:XL minife:v7:XL:3 minife:v8:XL:3 minife:ref_cusparse:XL:3" \
#     bash profiling/tools/rigorous.sh
# Optional: WARMUP (default 5), CALLS (default 30), TIMEOUT seconds per process (default 900).
#
# The body is one function called on the last line, so bash parses the whole file before running it.
set -uo pipefail

main() {
  cd "$(dirname "$0")/../.." || exit 1
  source .venv/bin/activate
  ulimit -s "$(ulimit -H -s)"
  local warmup=${WARMUP:-5} calls=${CALLS:-30} timeout=${TIMEOUT:-900}
  local status=0 entry kernel version preset procs i env_dir=""
  for entry in ${RUNS:?set RUNS=\"<kernel>:<version>:<preset>[:<processes>] ...\"}; do
    IFS=: read -r kernel version preset procs <<< "$entry"
    if [[ -z $env_dir ]]; then
      env_dir=profiling/$kernel/rigorous
      mkdir -p "$env_dir"
      {
        echo "# $(date -Is) node $(hostname)"
        nvidia-smi --query-gpu=name,driver_version,vbios_version,memory.total,clocks.max.sm,clocks.max.mem,power.limit \
          --format=csv
        python -c "import torch, triton, cupy, numpy; print('torch', torch.__version__, 'cuda', torch.version.cuda, \
'triton', triton.__version__, 'cupy', cupy.__version__, 'numpy', numpy.__version__)"
        git rev-parse --short HEAD
        nvidia-smi -q -d CLOCK,PERFORMANCE,TEMPERATURE
      } > "$env_dir/environment_before.txt" 2>&1
    fi
    for ((i = 1; i <= ${procs:-1}; i++)); do
      local out=profiling/$kernel/rigorous/run$i
      mkdir -p "$out"
      if [[ $version == ref_cusparse ]]; then
        timeout "$timeout" python "profiling/tools/reference_cusparse_$kernel.py" --preset "$preset" \
          --warmup "$warmup" --calls "$calls" --out "$out" || { echo "!!! $entry run$i"; status=1; }
      else
        timeout "$timeout" python profiling/tools/profile_kernel.py --kernel "$kernel" --version "$version" \
          --preset "$preset" --warmup "$warmup" --calls "$calls" --out "$out" || { echo "!!! $entry run$i"; status=1; }
      fi
    done
  done
  [[ -n $env_dir ]] && nvidia-smi -q -d CLOCK,PERFORMANCE,TEMPERATURE > "$env_dir/environment_after.txt" 2>&1
  return $status
}

main "$@"; exit $?
