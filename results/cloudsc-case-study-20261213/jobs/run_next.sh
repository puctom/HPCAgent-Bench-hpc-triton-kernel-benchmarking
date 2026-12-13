#!/bin/bash -l
#SBATCH --job-name=cloudsc-next
#SBATCH --gpus=5060ti:1
#SBATCH --account=dphpc
#SBATCH --time=60
#SBATCH --mem=40G
#SBATCH --output=run_next_%j.log
# Safe-division experiment, plus the steps that failed in run_rest (they used a broken persistent file).
# The baseline here is cloudsc_monolith_persistent_regcap.py: the same kernel, with MAXNREG left unset.
# Submit from ~/play:  cd ~/play && sbatch run_next.sh

source ~/hb-env.sh
P=~/play
R=$P/results
mkdir -p "$R"
BASE=$P/cloudsc_monolith_persistent_regcap.py
HOT=$P/cloudsc_monolith_persistent_divhot.py
ALL=$P/cloudsc_monolith_persistent_divall.py
FP32=$P/cloudsc_monolith_persistent_fp32.py
PROBE="python $P/probe_monolith.py --csv $R/timings3.csv"
step() { echo; echo "=== $(date +%H:%M:%S) $*"; }

step "0. check the files"
missing=0
for f in probe_monolith.py precision_check.py compare_exact.py cloudsc_monolith_persistent_regcap.py \
         cloudsc_monolith_persistent_divhot.py cloudsc_monolith_persistent_divall.py cloudsc_monolith_persistent_fp32.py; do
    [ -f "$P/$f" ] || { echo "missing $P/$f"; missing=1; }
done
grep -q "maxnreg" $P/probe_monolith.py || { echo "probe_monolith.py is an old version"; missing=1; }
[ $missing = 1 ] && exit 1
echo "all files present"

step "1. safe division at XL: baseline, hot divisions only (33), all divisions (138; long compile)"
$PROBE --label division-base --preset XL --variants 32:1 --reps 5 --module $BASE
$PROBE --label division-hot --preset XL --variants 32:1 --reps 5 --module $HOT
$PROBE --label division-all --preset XL --variants 32:1 --reps 5 --module $ALL

step "2. bit-identical outputs at M?"
python $P/compare_exact.py --preset M --base $BASE --test $HOT $ALL | tee "$R/compare_exact_m.txt"

step "3. size sweep, persistent: S to XL"
for s in S M L XL; do
    $PROBE --label sizes --preset $s --variants 32:1 --reps 5 --module $BASE
done

step "4. column grouping in the persistent kernel at XL"
$PROBE --label grouping --preset XL --variants 32:1,64:2,16:1 --reps 5 --module $BASE

step "5. precision: fp32 against fp64 at M"
python $P/precision_check.py --preset M --fp64 $BASE --fp32 $FP32 --csv "$R/precision_m.csv" | tee "$R/precision_m.txt"

step "done"
cd "$P" && tar czf results3.tgz results/timings3.csv results/compare_exact_m.txt results/precision_m.* run_next_*.log \
    && echo "packed ~/play/results3.tgz"
