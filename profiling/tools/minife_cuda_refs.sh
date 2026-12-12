#!/usr/bin/env bash
# The two CUDA miniFE codes minife is compared against, built and run at our XL size (-nx 192 -ny 192 -nz 192 =
# 193^3 = 7,189,057 rows; miniFE does 200 CG iterations, fp64). Third-party code: sources are cloned into DIR, never
# into this repo. Provenance and patches: profiling/tools/minife_refs/PROVENANCE.md.
#
#   bash profiling/tools/minife_cuda_refs.sh build DIR
#       clone Mantevo miniFE @ c79e0f7 and HeCBench @ 2f51b88 into DIR; miniFE: apply miniFE_sm120.patch (sm_120 port),
#       copy cuda/src to cuda/src_nompi and apply miniFE_nompi_Makefile.patch (no MPI), make; HeCBench miniFE-cuda:
#       make ARCH=sm_120 CFLAGS=-O3, unmodified. Needs nvcc >= 12.8 (sm_120): module cuda/12.9.
#   bash profiling/tools/minife_cuda_refs.sh run DIR OUT_OFFICIAL OUT_HECBENCH N_OFFICIAL N_HECBENCH [nsys]
#       N_OFFICIAL / N_HECBENCH runs of each code, in its OUT folder (run<i>.log plus miniFE's YAML report); with
#       "nsys", one more run of each under Nsight Systems and its per-kernel GPU time table
#       kernels_cuda_gpu_kern_sum.csv in the same folder (raw .nsys-rep in results/).
#
# The measurements in the repo were made with (inside a GPU job, from the repo root):
#   run DIR profiling/minife/reference_official_cuda profiling/minife/reference_hecbench_cuda 3 3 nsys
#   run DIR profiling/minife/rigorous/official profiling/minife/rigorous/hecbench 10 5
set -uo pipefail

SIZE=(-nx 192 -ny 192 -nz 192)

build() {
  local dir=$1 here=$PWD/profiling/tools/minife_refs
  mkdir -p "$dir" && cd "$dir" || return 1
  [[ -d miniFE ]] || git clone https://github.com/Mantevo/miniFE.git || return 1
  # back to the pinned, unpatched tree (drops an earlier build's patch, src_nompi copy and objects), so build can rerun
  git -C miniFE checkout -q -f c79e0f7 && git -C miniFE clean -q -f -d -x || return 1
  git -C miniFE apply "$here/miniFE_sm120.patch" || return 1
  cp -r miniFE/cuda/src miniFE/cuda/src_nompi && (cd miniFE && patch -p1 < "$here/miniFE_nompi_Makefile.patch") || return 1
  make -C miniFE/cuda/src_nompi || return 1
  [[ -d HeCBench ]] || git clone --filter=blob:none https://github.com/zjin-lcf/HeCBench.git || return 1
  git -C HeCBench checkout -q 2f51b88 || return 1
  make -C HeCBench/src/miniFE-cuda/src ARCH=sm_120 CFLAGS=-O3
}

run_one() {  # name exe n_runs out nsys
  local name=$1 exe=$2 n=$3 out=$4 nsys=$5 repo=$PWD i status=0
  mkdir -p "$out" results
  (cd "$out" && for ((i = 1; i <= n; i++)); do
     timeout 300 "$exe" "${SIZE[@]}" > "run$i.log" 2>&1 || { echo "!!! $name run $i failed"; exit 1; }
   done) || status=1
  if [[ $nsys == nsys ]]; then
    (cd "$out" && timeout 600 nsys profile -o "$repo/results/minife_${name}_cuda" --force-overwrite true --stats=false \
       "$exe" "${SIZE[@]}" > nsys_run.log 2>&1 && \
     timeout 300 nsys stats --report cuda_gpu_kern_sum --format csv --force-overwrite=true --output kernels \
       "$repo/results/minife_${name}_cuda.nsys-rep" > /dev/null 2>&1) || { echo "!!! $name nsys failed"; status=1; }
  fi
  return $status
}

main() {
  cd "$(dirname "$0")/../.." || exit 1
  source /etc/profile.d/modules.sh && module load cuda/12.9
  local mode=${1:?build|run} dir=${2:?DIR}
  case $mode in
    build) build "$(realpath -m "$dir")" ;;
    run)
      local status=0
      dir=$(realpath "$dir")
      echo "# $(date -Is) node $(hostname) $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
      run_one official "$dir/miniFE/cuda/src_nompi/miniFE.x" "${5:?N_OFFICIAL}" "${3:?OUT_OFFICIAL}" "${7:-}" || status=1
      run_one hecbench "$dir/HeCBench/src/miniFE-cuda/src/main" "${6:?N_HECBENCH}" "${4:?OUT_HECBENCH}" "${7:-}" \
        || status=1
      return $status ;;
    *) echo "unknown mode $mode (build|run)"; return 1 ;;
  esac
}

main "$@"; exit $?
