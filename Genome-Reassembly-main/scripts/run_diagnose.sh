#!/bin/bash
# run_diagnose.sh -- misassembly diagnostic for 5 assemblies (21x). Run in ~/work, gnn env, minimap2 on PATH.
# Usage: ./run_diagnose.sh reads21.unitigs.fa cv_results/graph_21x_cv_all_preds.csv edge_scores_21x.csv genome.fasta
set -e
U=$1; P=$2; E=$3; G=$4; D=diag_21x; mkdir -p $D
W="python repeat_aware_walker.py --unitigs $U"
$W --mode greedy --out $D/greedy.fa --paths $D/greedy.paths > /dev/null
$W --mode heuristic --cov-ratio 2 --out $D/rules.fa --paths $D/rules.paths > /dev/null
$W --preds $P --mode pred --thr 0.5 --min-len 64 --with-heuristic --out $D/predh_t05.fa --paths $D/predh_t05.paths > /dev/null
$W --preds $P --mode pred --thr 0.5 --min-len 64 --edge-scores $E --edge-thr 0.9 --with-heuristic --out $D/predeh_t05.fa --paths $D/predeh_t05.paths > /dev/null
$W --preds $P --mode pred --thr 0.9 --min-len 64 --edge-scores $E --edge-thr 0.9 --with-heuristic --out $D/predeh_t09.fa --paths $D/predeh_t09.paths > /dev/null
for n in greedy rules predh_t05 predeh_t05 predeh_t09; do
  echo "===== $n"
  python diagnose_misassemblies.py --contigs $D/$n.fa --paths $D/$n.paths --unitigs $U --preds $P --genome $G --out $D/$n 2>&1 | tee $D/$n.log
done 
echo DIAG DONE
