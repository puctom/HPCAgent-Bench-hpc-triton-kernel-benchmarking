#!/bin/bash -l
#SBATCH --job-name=cloudsc-stack
#SBATCH --gpus=5060ti:1
#SBATCH --account=dphpc
#SBATCH --time=60
#SBATCH --mem=40G
#SBATCH --output=run_stack_%j.log
# One job, three versions at preset XL, so the two changes can be shown stacked on one chart:
#   16 launches (the original, as on main) -> 1 launch (persistent) -> 1 launch + safe division.
# The three run interleaved, three rounds, so a slow phase of the GPU hits all versions alike.
# Unpack stack_job.tgz in ~/play, then:  cd ~/play && sbatch run_stack.sh

source ~/hb-env.sh
P=~/play
R=$P/results
mkdir -p "$R"
CSV=$R/stack.csv
rm -f "$CSV"
OLD=$P/cloudsc_monolith_triton_chunked.py
ONE=$P/cloudsc_monolith_persistent_regcap.py
DIV=$P/cloudsc_monolith_triton_new.py
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "0. check the files"
ok=1
grep -q "SCRATCH_BYTES" $OLD && ! grep -q "for tile in range" $OLD || { echo "$OLD is not the 16-launch version"; ok=0; }
grep -q "for tile in range" $ONE && ! grep -q "def dv(" $ONE || { echo "$ONE is not the plain one-launch version"; ok=0; }
grep -q "for tile in range" $DIV && grep -q "def dv(" $DIV || { echo "$DIV is not the safe-division version"; ok=0; }
grep -q "maxnreg" $P/probe_monolith.py || { echo "probe_monolith.py is an old version"; ok=0; }
[ $ok = 1 ] || exit 1
md5sum $OLD $ONE $DIV $P/probe_monolith.py
nvidia-smi --query-gpu=name,clocks.max.sm,temperature.gpu --format=csv

for round in 1 2 3; do
    step "round $round: 16 launches"
    python $P/probe_monolith.py --csv "$CSV" --label "16 launches" --preset XL --variants 32:1 --reps 5 --module $OLD
    step "round $round: 1 launch"
    python $P/probe_monolith.py --csv "$CSV" --label "1 launch" --preset XL --variants 32:1 --reps 5 --module $ONE
    step "round $round: 1 launch + safe division"
    python $P/probe_monolith.py --csv "$CSV" --label "1 launch + safe division" --preset XL --variants 32:1 --reps 5 \
        --module $DIV
done

step "done"
cd "$P" && tar czf results_stack.tgz results/stack.csv run_stack_*.log && echo "packed ~/play/results_stack.tgz"
