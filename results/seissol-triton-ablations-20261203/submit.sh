#!/usr/bin/env bash
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd)
sbatch --parsable --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 --mem=24G --time=00:55:00 --job-name=seissol-ablate --output="$out/slurm-%j.log" "$out/run.sh" "$out"
