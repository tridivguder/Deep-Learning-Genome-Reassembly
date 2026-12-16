#!/bin/bash
# run_support.sh -- assemblies with the read-support join filter, then QUAST. Run in ~/work (gnn env).
# Usage: ./run_support.sh reads21.unitigs.fa cv_results/graph_21x_cv_all_preds.csv edge_scores_21x.csv link_support_21x.csv genome.fasta
# Variants (support veto = junction read count c32 < max(1, frac x min coverage); frac 0 = only joins no read crosses):
#   sup0 / sup1       greedy walk + support (frac 0 / 0.1)           -> is support alone enough?
#   heur_sup0         mutual-best + coverage ratio 2 + support 0      -> rules + support
#   predhs_t05/t09    model blocking + rules + support 0
#   predehs_t05/t09   model blocking + edge veto + rules + support 0
set -e
U=$1; P=$2; E=$3; S=$4; G=$5; D=${OUT:-support_21x}; mkdir -p $D
W="python repeat_aware_walker.py --unitigs $U"
b() { n=$1; shift; echo "== $n"; $W "$@" --out $D/$n.fa --paths $D/$n.paths | tail -2 | head -1; }
b sup0 --mode greedy --support $S --support-frac 0
b sup1 --mode greedy --support $S --support-frac 0.1
b heur_sup0 --mode heuristic --cov-ratio 2 --support $S --support-frac 0
for t in 0.5 0.9; do tg=$(echo $t | tr -d .)
  b predhs_t$tg --preds $P --mode pred --thr $t --min-len 64 --with-heuristic --cov-ratio 2 --support $S --support-frac 0
  b predehs_t$tg --preds $P --mode pred --thr $t --min-len 64 --edge-scores $E --edge-thr 0.9 --with-heuristic --cov-ratio 2 --support $S --support-frac 0
done
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
quast.py $D/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
cd $D/quast && column -t -s$'\t' report.tsv | grep -E "^(Assembly|# misassemblies|N50|NGA50|Genome fraction|Largest contig|# contigs  )"
echo SUPPORT DONE
