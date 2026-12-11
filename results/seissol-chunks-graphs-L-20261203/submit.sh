#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")" && pwd)
stage=${1:?chunks or graph}
tree="$root/tree"
if [[ "$stage" == "graph" ]]; then tree="$root/graph/tree"; fi
sbatch --parsable --account=dphpc --partition=jobs --gpus=5060ti:1 --cpus-per-task=3 --mem=24G --time=00:40:00 --job-name="seissol-$stage" --output="$root/$stage/slurm-%j.log" "$root/$stage/run.sh" "$root/$stage" "$tree"
