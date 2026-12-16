#!/bin/bash
# run_diagnose_42x.sh -- misassembly diagnostic at 42x (breakpoints traced to joins; windowed "true repeat nearby" test)
# plus the oracle ceiling (perfect repeat labels). Run in ~/work, gnn env; minimap2 comes from ~/miniforge3/bin.
# Usage: ./run_diagnose_42x.sh [preds.csv]   default cv_results_42x70/graph_42x_cvs_base_preds.csv
set -e
export PATH=$PATH:~/miniforge3/bin
U=work42/reads42.unitigs.fa; P=${1:-cv_results_42x70/graph_42x_cvs_base_preds.csv}; S=link_support_42x.csv; G=genome.fasta
A=assembly_42x_cov70; D=diag_42x; mkdir -p $D
W="python repeat_aware_walker.py --unitigs $U"
# oracle ceiling: block every true-repeat unitig >= 64 bp (diagnostic only; uses reference labels), rules and rules + support
[ -s $A/oracleh.fa ] || $W --preds $P --mode oracle --thr 0.5 --min-len 64 --with-heuristic --cov-ratio 2 --out $A/oracleh.fa --paths $A/oracleh.paths | tail -2 | head -1
[ -s $A/oraclehs.fa ] || $W --preds $P --mode oracle --thr 0.5 --min-len 64 --with-heuristic --cov-ratio 2 --support $S --support-frac 0 --out $A/oraclehs.fa --paths $A/oraclehs.paths | tail -2 | head -1
d() { n=$1; thr=$2; echo "===== $n (annotation thr $thr)"
  python diagnose_misassemblies.py --contigs $A/$n.fa --paths $A/$n.paths --unitigs $U --preds $P --genome $G --thr $thr --threads 4 --out $D/$n 2>&1 | tee $D/$n.log; }
d greedy 0.5
d rules 0.5
d sup0 0.5
d predh_t05 0.5
d predhs_t05 0.5
d predhs_t09 0.9
d oracleh 0.5
d oraclehs 0.5
echo DIAG42 DONE
