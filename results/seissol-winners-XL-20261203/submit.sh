#!/usr/bin/env bash
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd)
sbatch --parsable --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 --mem=48G --time=00:40:00 --job-name=seissol-xl --output="$out/slurm-%j.log" "$out/run.sh" "$out"
