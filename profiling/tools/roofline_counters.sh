#!/usr/bin/env bash
# Hardware counters for the roofline: Nsight Compute over EVERY kernel of one steady-state call, only the counters
# the roofline needs (no sections):
#   fp64 work : sm__sass_thread_inst_executed_op_{dadd,dmul,dfma}_pred_on.sum   (flops = DADD + DMUL + 2 DFMA)
#   traffic   : dram__bytes_op_read.sum, dram__bytes_op_write.sum, lts__t_bytes.sum (L2)
#   time      : gpu__time_duration.sum
#
# Each entry of RUNS is <kernel>:<version>:<preset>. For each, profile_kernel.py --capture runs one warm-up call (Triton
# compiles) and then ONE call between cudaProfilerStart/Stop, which ncu records (--profile-from-start off).
#   raw report -> results/<kernel>_roofline/<version>_<preset>.ncu-repz   (ignored by git, large)
#   per-kernel CSV -> profiling/<kernel>/roofline/<version>_<preset>.csv  (input of roofline_minife.py / plots_sptrsv.py)
#
# CLOCK_CONTROL is passed to ncu --clock-control (default none: the GPU runs at its normal clocks). The counted flops
# and bytes do not depend on the clocks, only gpu__time_duration does; the roofline's times come from the CLI anyway.
#
# Usage, from the repo root, inside one GPU job:
#   RUNS="minife:v8:XL minife:v7:XL" bash profiling/tools/roofline_counters.sh
#
# The body is one function called on the last line, so bash parses the whole file before running it.
set -uo pipefail

METRICS=sm__sass_thread_inst_executed_op_dadd_pred_on.sum,sm__sass_thread_inst_executed_op_dmul_pred_on.sum
METRICS+=,sm__sass_thread_inst_executed_op_dfma_pred_on.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum
METRICS+=,lts__t_bytes.sum,gpu__time_duration.sum

main() {
  cd "$(dirname "$0")/../.." || exit 1
  source .venv/bin/activate
  ulimit -s "$(ulimit -H -s)"
  # Nsight Compute is not on the GPU nodes' default PATH (same ncu as profile.sh).
  export PATH="$PATH:${NCU_DIR:-/cluster/data/cuda/x86_64/13.2/bin}"
  local status=0 entry kernel version preset raw out rep
  echo "# $(date -Is) node $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader); $(ncu --version | tail -1)"
  for entry in ${RUNS:?set RUNS=\"<kernel>:<version>:<preset> ...\"}; do
    IFS=: read -r kernel version preset <<< "$entry"
    raw=results/${kernel}_roofline
    out=profiling/$kernel/roofline
    mkdir -p "$raw" "$out"
    if timeout "${TIMEOUT:-1500}" ncu --profile-from-start off --clock-control "${CLOCK_CONTROL:-none}" \
         --metrics "$METRICS" --force-overwrite -o "$raw/${version}_$preset" \
         python profiling/tools/profile_kernel.py --kernel "$kernel" --version "$version" --preset "$preset" \
         --capture --warmup 1 > "$raw/${version}_$preset.log" 2>&1; then
      rep="$raw/${version}_$preset.ncu-repz"; [[ -f $rep ]] || rep="$raw/${version}_$preset.ncu-rep"
      ncu --import "$rep" --csv --page raw > "$out/${version}_$preset.csv" 2>&1 || { echo "!!! export $entry"; status=1; }
      echo "$entry: $(($(wc -l < "$out/${version}_$preset.csv") - 2)) kernels"
    else
      echo "!!! ncu $entry failed or timed out (see $raw/${version}_$preset.log)"; status=1
    fi
  done
  return $status
}

main "$@"; exit $?
