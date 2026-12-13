#!/bin/bash
#SBATCH -A dphpc
#SBATCH -p jobs
#SBATCH --gpus 5060ti:1
#SBATCH --nodelist=studgpu-node01
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -J cs-baseline
#SBATCH -o /scratch/users/ygueldal/case_study/logs/baseline-%j.log
# Extra comparison points that are not Triton versions: Jan's cuSPARSE/cuBLAS references for minife and
# sptrsv_level (his scripts, run from his checkout jan/reproducibility @ 9472bb9fa with its own venv, unchanged).
# They time like the harness (fresh device copies before each call, CUDA events, 1 warm-up) but outside it.
# Three independent processes per reference (repeat 1-3), 10 timed calls each, XL.
#   sbatch case_study_data/jobs/baseline.sbatch
# Output: case_study_data/raw/baseline/<job>/{minife,sptrsv_level}/rep<i>/ref_cusparse_XL.{json,md}, job.json.
set -uo pipefail

main() {
  . /scratch/users/ygueldal/case_study/repo/case_study_data/jobs/env.sh
  local out=$REPO/case_study_data/raw/baseline/$SLURM_JOB_ID
  mkdir -p "$out"
  job_facts baseline "" > "$out/job.json"; cat "$out/job.json"
  local jan=/scratch/users/ygueldal/sparse_lab/repo i
  cd "$jan" || exit 1
  source .venv/bin/activate
  export HPCAGENT_BENCH_HOST_PYTHON=$jan/.venv/bin/python
  . hpcagent_bench/cluster/env.sh
  echo "jan checkout $(git rev-parse --short HEAD), python $(command -v python)"
  for i in 1 2 3; do
    echo "=== $(date +%T) minife cuSPARSE+cuBLAS, repeat $i"
    timeout 30m python profiling/tools/reference_cusparse_minife.py --preset XL --warmup 1 --calls 10 \
      --out "$out/minife/rep$i" 2>&1 | grep -vi warn | tail -3
    echo "=== $(date +%T) sptrsv_level cuSPARSE SpSV, repeat $i"
    timeout 30m python profiling/tools/reference_cusparse_sptrsv.py --preset XL --mode both --warmup 1 --calls 10 \
      --out "$out/sptrsv_level/rep$i" 2>&1 | grep -vi warn | tail -3
  done
  echo ALLDONE
}

main "$@"
