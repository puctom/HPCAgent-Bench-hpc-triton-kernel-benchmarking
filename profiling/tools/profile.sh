#!/usr/bin/env bash
# Profile Triton kernel versions: torch.profiler breakdown, Nsight Systems timeline, Nsight Compute metrics.
#
# Each entry of RUNS is <kernel>:<version>:<preset>[:<passes>[:<warmup>]]. For each, up to three passes over the harness's own inputs
# (profile_kernel.py; inputs on the GPU before anything is measured):
#   1. torch.profiler: 1 warm-up call (Triton compiles) + 1 profiled call: per-kernel/category breakdown,
#      GPU busy vs host time
#        -> profiling/<kernel>/profiles/<version>_<preset>.{json,md}
#   2. nsys: timeline of ONE call (cudaProfilerApi capture range); no warm-up, Triton's disk cache is warm
#        -> results/<kernel>_profile/<version>_<preset>.nsys-rep (raw, ignored)
#        -> profiling/<kernel>/profiles/<version>_<preset>.nsys.txt (kernel + API summaries)
#   3. ncu: (no warm-up) the first NCU_COUNT launches matching NCU_KERNELS inside that call (speed of light, memory
#      workload, occupancy, launch stats, warp stall reasons, scheduler)
#        -> results/<kernel>_profile/<version>_<preset>.ncu-repz (raw, ignored; .ncu-rep before ncu 2026.3)
#        -> profiling/<kernel>/profiles/<version>_<preset>.ncu.txt (details page)
# A failing pass is reported and the next one still runs. <passes> is a '+'-joined subset of torch+nsys+ncu
# (default all three); <warmup> is the torch pass's warm-up calls (default 1; 0 is enough when a smaller preset
# of the same version ran first in the job, as Triton's disk cache then holds the compiled kernels). Expensive
# entries (naive minife at XL: ~15 s per call) use e.g. "minife:v0:XL:torch:0" = one call in total.
#
# Usage, from the repo root, as ONE job (ask before submitting, see working rules):
#   RUNS="minife:v8:M minife:v8:XL sptrsv_level:v5_vector_row:XL" srun -A dphpc --gpus 5060ti:1 -t <min> bash profiling/tools/profile.sh
#
# Optional: NCU_EXTRA = more ncu arguments, e.g. "--section ComputeWorkloadAnalysis" (per-pipe utilization).
#
# The body is one function called on the last line, so bash parses the whole file before running it.
set -uo pipefail

#: Kernels Nsight Compute profiles, per CG kernel (regex on the kernel name; every SpMV variant contains "spmv"
#: or is v0's matvec_kernel), and how many launches: enough to reach the first SpMV launches of a call.
declare -A NCU_KERNELS=(
  [minife]="matvec_kernel|spmv|dot_|sum_|vector_update_kernel|residual_kernel|update_._kernel"
  [sgs_pcg]="sgs_apply_kernel|spmv|dot_kernel"
  [cg]="spmv_kernel"
  [sptrsv_level]="sptrsv"
)
declare -A NCU_COUNT=([minife]=12 [sgs_pcg]=3 [cg]=2 [sptrsv_level]=1)

main() {
  cd "$(dirname "$0")/../.." || exit 1
  source .venv/bin/activate
  . hpcagent_bench/cluster/env.sh
  # Nsight Compute is not on the GPU nodes' default PATH; it ships with the CUDA module (cuda/13.2 matches
  # torch's cu132 and supports the RTX 5060 Ti). Appended, not `module load`, so nothing else (nsys, the CUDA
  # libraries torch loads) changes.
  export PATH="$PATH:${NCU_DIR:-/cluster/data/cuda/x86_64/13.2/bin}"
  echo "# $(date -Is) node $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
  echo "# commit $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- hpcagent_bench || echo ' (+uncommitted changes)')"
  echo "# $(nsys --version 2>&1 | head -1); ncu $(ncu --version 2>&1 | tail -1)"

  local status=0 entry kernel version preset passes warmup prof raw py
  py=profiling/tools/profile_kernel.py
  for entry in ${RUNS:?set RUNS=\"<kernel>:<version>:<preset> ...\"}; do
    IFS=: read -r kernel version preset passes warmup <<< "$entry"
    passes=${passes:-torch+nsys+ncu}; passes=" ${passes//+/ } "; warmup=${warmup:-1}
    prof=profiling/$kernel/profiles; raw=results/${kernel}_profile
    mkdir -p "$prof" "$raw"
    local stem=${version}_${preset} args=(--kernel "$kernel" --version "$version" --preset "$preset")

    if [[ $passes == *" torch "* ]]; then
      echo "=== $entry: torch.profiler ==="
      python "$py" "${args[@]}" --warmup "$warmup" || { echo "!!! torch pass failed: $entry"; status=1; }
    fi
    if [[ $passes == *" nsys "* ]]; then
      echo "=== $entry: nsys ==="
      if nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda,osrt \
           --force-overwrite=true -o "$raw/$stem" python "$py" "${args[@]}" --capture --warmup 0; then
        nsys stats --report cuda_gpu_kern_sum --report cuda_api_sum --report cuda_gpu_mem_time_sum \
            --force-export=true "$raw/$stem.nsys-rep" > "$prof/$stem.nsys.txt" 2>&1
      else
        echo "!!! nsys pass failed: $entry"; status=1
      fi
    fi
    if [[ $passes == *" ncu "* ]]; then
      echo "=== $entry: ncu ==="
      if ncu --profile-from-start off --kernel-name "regex:${NCU_KERNELS[$kernel]}" \
           --launch-count "${NCU_COUNT[$kernel]}" --section SpeedOfLight --section MemoryWorkloadAnalysis \
           --section Occupancy --section LaunchStats --section WarpStateStats --section SchedulerStats ${NCU_EXTRA:-} --force-overwrite -o "$raw/$stem" \
           python "$py" "${args[@]}" --capture --warmup 0; then
        # ncu >= 2026.3 writes a compressed .ncu-repz; older versions a .ncu-rep.
        local rep="$raw/$stem.ncu-repz"; [[ -f $rep ]] || rep="$raw/$stem.ncu-rep"
        ncu --import "$rep" --page details > "$prof/$stem.ncu.txt" 2>&1
      else
        echo "!!! ncu pass failed: $entry"; status=1
      fi
    fi
  done
  return $status
}

main "$@"; exit $?
