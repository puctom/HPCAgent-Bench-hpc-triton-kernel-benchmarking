# The environment every case-study job sources (bash). Cluster paths: the worktree of branch case-study-data and
# its venv (venvs/case-study-x86_64, uv sync --locked --extra nvgpu from this worktree).
export CS=/scratch/users/ygueldal/case_study
export REPO=$CS/repo
export VENV=/scratch/users/ygueldal/venvs/case-study-x86_64
export PATH=$VENV/bin:$PATH
export HPCAGENT_BENCH_HOST_PYTHON=$VENV/bin/python
export NCU=/cluster/data/cuda/x86_64/13.2/bin/ncu
. /etc/profile.d/modules.sh && module add cuda/13.0 >/dev/null 2>&1  # NVRTC/nvcc for the CuPy-compiled kernels
cd "$REPO" || exit 1
. hpcagent_bench/cluster/env.sh
ulimit -s "$(ulimit -H -s)"                       # the compiled reference refuses a lower stack soft limit
export HPCAGENT_BENCH_GRADING_SEAL=false          # no user namespaces on the cluster for the grading sandbox
export HPCAGENT_BENCH_JUDGE_CPU_SLOTS_PER_NODE=1
unset PYTHONPATH

# One line of facts about this job's machine and software, as JSON (job.json).
job_facts() {  # $1 kind, $2 repeat index ('' for none)
  python - "$1" "$2" <<'EOF'
import json, platform, socket, subprocess, sys, datetime
import torch, triton, cupy
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip().split(", ")
cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "status", "--porcelain", "--", "hpcagent_bench", "case_study_data/versions",
                        "case_study_data/tools", "case_study_data/manifest.toml"],
                       capture_output=True, text=True).stdout.strip()
print(json.dumps({
    "job_id": int(__import__("os").environ.get("SLURM_JOB_ID", "0")), "kind": sys.argv[1],
    "repeat_idx": int(sys.argv[2]) if sys.argv[2] else None,
    "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "node": socket.gethostname().split(".")[0], "gpu": smi[0], "driver": smi[1] if len(smi) > 1 else "",
    "cuda": torch.version.cuda, "torch": torch.__version__, "triton": triton.__version__, "cupy": cupy.__version__,
    "python": platform.python_version(), "cpu": cpu, "repo_commit": commit, "dirty": dirty}))
EOF
}

# Refuse to run on a checkout whose harness or versions differ from the commit (the data would not match it).
require_clean() {
  local d
  d=$(git status --porcelain -- hpcagent_bench case_study_data/versions case_study_data/tools case_study_data/manifest.toml)
  if [ -n "$d" ]; then echo "refusing: uncommitted changes in the checkout:"; echo "$d"; exit 1; fi
}
