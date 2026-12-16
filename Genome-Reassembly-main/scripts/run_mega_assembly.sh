#!/bin/bash
# Repeat-aware joining on top of the cleaned MEGAHIT k=31 contigs. Needs cv_mega/graph_mega_cvs_base_preds.csv (GraphSAGE CV on graph_mega).
# Baselines: the cleaned contigs themselves, greedy, rules, rules + support; model rows at several thresholds. ~10 min.
set -e
U=work_mega/mega31.unitigs.fa; S=link_support_mega.csv; G=genome.fasta; D=assembly_mega; P=${1:-cv_mega/graph_mega_cvs_base_preds.csv}
mkdir -p $D; cp $U $D/cleaned_raw.fa
W="python repeat_aware_walker.py --unitigs $U"
b() { n=$1; shift; [ -s $D/$n.fa ] || { echo "== $n"; $W "$@" --out $D/$n.fa | tail -2 | head -1; }; }
b greedy --mode greedy
b rules --mode heuristic --cov-ratio 2
b sup0 --mode greedy --support $S --support-frac 0
b rules_sup0 --mode heuristic --cov-ratio 2 --support $S --support-frac 0
b ctx0 --mode greedy --support $S --support-frac 0 --support-col ctx
b rules_ctx0 --mode heuristic --cov-ratio 2 --support $S --support-frac 0 --support-col ctx
for t in 0.1 0.3 0.5 0.7 0.9 0.97 0.99; do
  b sage_t$t --preds $P --mode pred --thr $t --min-len 64 --with-heuristic --cov-ratio 2 --support $S --support-frac 0 --support-col ctx
done
for t in 0.5 0.9; do
  b sagec32_t$t --preds $P --mode pred --thr $t --min-len 64 --with-heuristic --cov-ratio 2 --support $S --support-frac 0
done
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r genome.fasta --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
python frontier_summary.py --report $D/quast/report.tsv --out $D
column -t -s$'\t' $D/quast/report.tsv | grep -E "^(Assembly|# contigs  |N50|NGA50|# misassemblies|Genome fraction)"
