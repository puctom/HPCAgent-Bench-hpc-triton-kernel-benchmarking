#!/bin/bash
#SBATCH -A dphpc
#SBATCH -p jobs
#SBATCH --gpus 5060ti:1
#SBATCH --nodelist=studgpu-node01
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH -J cs-profrange
#SBATCH -o /scratch/users/ygueldal/case_study/logs/profile_range-%j.log
# Memory traffic of ONE whole timed harness call per version, measured as one range with warm caches: the counters
# cover the call from cudaProfilerStart to cudaProfilerStop (the hook brackets the first timed call; range replay
# profiles exactly those start/stop ranges, so --profile-from-start is not used), ncu neither
# flushes the caches (--cache-control none) nor replays single kernels (--replay-mode app-range: the whole program
# is rerun per counter pass; these few counters need one). So L2 reuse between kernels and device copies count as
# in the real run. The kernel-replay profile job (profile.sbatch) flushes L2 before every kernel and therefore
# over-counts DRAM bytes for versions that rely on L2 reuse between kernels.
#   sbatch case_study_data/jobs/profile_range.sbatch      # optional ONLY="kernel:label ...", PRESET
# Output: case_study_data/raw/profile_range/<job>/ = job.json, versions.tsv, <kernel>/<label>.ncu-repz (not in git),
# <kernel>/<label>.csv (ncu --page raw), logs/.
set -uo pipefail

METRICS=dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,gpu__time_duration.sum

main() {
  . /scratch/users/ygueldal/case_study/repo/case_study_data/jobs/env.sh
  require_clean
  local preset=${PRESET:-XL}
  local out=$REPO/case_study_data/raw/profile_range/$SLURM_JOB_ID
  [ "$preset" = XL ] || out=$REPO/case_study_data/raw/smoke/$SLURM_JOB_ID
  mkdir -p "$out/logs"
  export TRITON_CACHE_DIR=$CS/triton_cache/$SLURM_JOB_ID
  trap 'rm -rf "$TRITON_CACHE_DIR"; git checkout -q -- hpcagent_bench/benchmarks' EXIT
  job_facts profile "" > "$out/job.json"; cat "$out/job.json"; "$NCU" --version | tail -1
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
      timeout 60m "$NCU" --replay-mode app-range --cache-control none \
        --target-processes all --metrics "$METRICS" --force-overwrite \
        -o "$rep" hpcagent-bench run-framework -f triton -b "$kernel" -p "$preset" -d "$dtype" -r 1 \
        -t "$timeout" --no-validate --no-ledger --canon-db "$out/canon.db" --canon-run "$run" \
        > "$out/logs/$kernel/$label.log" 2>&1 < /dev/null
    rc=$?
    git checkout -q -- "$target"
    local repfile=""
    for ext in ncu-repz ncu-rep; do [ -f "$rep.$ext" ] && repfile=$rep.$ext; done
    if [ -n "$repfile" ]; then
      "$NCU" --import "$repfile" --csv --page raw > "$rep.csv" 2> "$out/logs/$kernel/$label.export.log"
      echo "    $(( $(grep -c '^"' "$rep.csv") - 2 )) range(s) captured, passes: $(grep -ho 'Profiling.*[0-9]\+ pass[a-z]*' "$out/logs/$kernel/$label.log" | sort -u | tr '\n' ' ')"
    else
      echo "    NO REPORT (see logs/$kernel/$label.log)"; rc=${rc/#0/99}
    fi
    echo -e "$kernel\t$label\t$run\t$sha\t$rc\t$(( $(date +%s) - start ))" >> "$out/versions.tsv"
    echo "    rc=$rc, $(( $(date +%s) - start )) s"
  done < "$out/runs.tsv"
  echo ALLDONE
}

main "$@"
