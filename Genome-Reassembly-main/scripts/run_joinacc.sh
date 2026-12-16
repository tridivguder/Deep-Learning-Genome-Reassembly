#!/bin/bash
# run_joinacc.sh -- join accuracy for a chosen set of assemblies (rebuilds them with --paths, no QUAST).
# Usage: OUT=tradeoff_v2 ./run_joinacc.sh unitigs.fa preds.csv unitigs_vs_ref.paf [thr=0.5] [ratio=2]
# Run from the gnn environment. Output: $OUT/joinacc/*.paths and $OUT/joinacc/table.tsv
set -e
U=$1; P=$2; PAF=$3; T=${4:-0.5}; R=${5:-2}
OUT=${OUT:-tradeoff}; HERE=$(cd "$(dirname "$0")" && pwd); D=$OUT/joinacc; mkdir -p $D
W="python $HERE/repeat_aware_walker.py --unitigs $U"
n=$($W --preds $P --mode pred --thr $T --min-len 64 --out $D/pred.fa --paths $D/pred.paths | grep -oP '^[0-9,]+(?= nodes)' | tr -d ',')
$W --mode greedy --out $D/greedy.fa --paths $D/greedy.paths > /dev/null
$W --mode mutual --out $D/mutual.fa --paths $D/mutual.paths > /dev/null
$W --mode heuristic --cov-ratio $R --out $D/heuristic.fa --paths $D/heuristic.paths > /dev/null
$W --preds $P --mode pred --thr $T --min-len 64 --with-heuristic --cov-ratio $R --out $D/predh.fa --paths $D/predh.paths > /dev/null
$W --mode random --n-block $n --min-len 64 --with-heuristic --cov-ratio $R --out $D/randomh.fa --paths $D/randomh.paths > /dev/null
$W --mode cov --n-block $n --min-len 64 --out $D/cov.fa --paths $D/cov.paths > /dev/null
python $HERE/join_accuracy.py --paf $PAF --paths $D/greedy.paths $D/mutual.paths $D/heuristic.paths $D/cov.paths $D/pred.paths $D/randomh.paths $D/predh.paths | tee $D/table.tsv
