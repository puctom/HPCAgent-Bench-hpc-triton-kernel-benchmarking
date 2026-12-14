#!/bin/bash
#SBATCH -A dphpc
#SBATCH -p jobs
#SBATCH --gpus 5060ti:1
#SBATCH --nodelist=studgpu-node01
#SBATCH --mem=96G
#SBATCH -t 16:00:00
#SBATCH -J cs-profile
#SBATCH -o /scratch/users/ygueldal/case_study/logs/profile-%j.log
# Nsight Compute counters (tools/metrics.tsv) for ONE timed harness call of every version at XL, then the work counts.
# The harness runs as in the timing jobs (run-framework, -r 1, no validation); the hook brackets the first timed call (after the warm-up) with
# cudaProfilerStart/Stop and ncu records only that range (--profile-from-start off), so the warm-up call is not in
# the report. Times under the profiler are not timings: take those from the timing jobs.
#   sbatch case_study_data/jobs/profile.sbatch            # optional ONLY="kernel:label ...", PRESET, SKIP_WORK=1
# Output: case_study_data/raw/profile/<job>/ = job.json, versions.tsv, <kernel>/<label>.ncu-repz (not in git),
# <kernel>/<label>.csv (ncu --page raw), logs/, work_counts.json.
set -uo pipefail

main() {
  . /scratch/users/ygueldal/case_study/repo/case_study_data/jobs/env.sh
  require_clean
  local preset=${PRESET:-XL}
  local out=$REPO/case_study_data/raw/profile/$SLURM_JOB_ID
  [ "$preset" = XL ] || out=$REPO/case_study_data/raw/smoke/$SLURM_JOB_ID
  mkdir -p "$out/logs"
  export TRITON_CACHE_DIR=$CS/triton_cache/$SLURM_JOB_ID
  trap 'rm -rf "$TRITON_CACHE_DIR"; git checkout -q -- hpcagent_bench/benchmarks' EXIT
  job_facts profile "" > "$out/job.json"; cat "$out/job.json"; "$NCU" --version | tail -1
  local metrics
  metrics=$(tail -n +2 case_study_data/tools/metrics.tsv | cut -f2 | paste -sd,)
  echo -e "kernel\tlabel\trun\tsha256\tstatus\tseconds" > "$out/versions.tsv"

  python case_study_data/tools/check.py --runs > "$out/runs.tsv" || exit 1
  local kernel label run dtype timeout vfile target sha start rc rep
  while IFS=$'\t' read -r kernel label run dtype timeout vfile target; do
    [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $kernel:$label "* ]] && continue
    cp "$vfile" "$target"
    sha=$(sha256sum "$target" | cut -d' ' -f1)
    mkdir -p "$out/$kernel" "$out/logs/$kernel"
    rep=$out/$kernel/$label
    echo "=== $(date +%T) $kernel $label"
    start=$(date +%s)
    CS_CAPTURE_TIMED=1 PYTHONPATH=$REPO/case_study_data/tools/hook \
      timeout 90m "$NCU" --profile-from-start off --target-processes all --metrics "$metrics" --force-overwrite \
        -o "$rep" hpcagent-bench run-framework -f triton -b "$kernel" -p "$preset" -d "$dtype" -r 1 \
        -t "$timeout" --no-validate --no-ledger --canon-db "$out/canon.db" --canon-run "$run" \
        > "$out/logs/$kernel/$label.log" 2>&1 < /dev/null
    rc=$?
    git checkout -q -- "$target"
    local repfile=""
    for ext in ncu-repz ncu-rep; do [ -f "$rep.$ext" ] && repfile=$rep.$ext; done  # 2026.3 writes .ncu-repz
    if [ -n "$repfile" ]; then
      "$NCU" --import "$repfile" --csv --page raw > "$rep.csv" 2> "$out/logs/$kernel/$label.export.log"
      echo "    $(( $(grep -c '^"' "$rep.csv") - 2 )) launches captured"
    else
      echo "    NO REPORT (see logs/$kernel/$label.log)"; rc=${rc/#0/99}
    fi
    echo -e "$kernel\t$label\t$run\t$sha\t$rc\t$(( $(date +%s) - start ))" >> "$out/versions.tsv"
    echo "    rc=$rc, $(( $(date +%s) - start )) s"
  done < "$out/runs.tsv"

  if [ -z "${SKIP_WORK:-}" ]; then
    echo "=== $(date +%T) work counts"
    (cd case_study_data/tools && python work_counts.py --out "$out/work_counts.json") 2>&1 | grep -vi warn
  fi
  echo ALLDONE
}

main "$@"
