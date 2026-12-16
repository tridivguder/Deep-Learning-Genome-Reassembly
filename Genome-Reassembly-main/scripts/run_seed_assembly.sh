#!/bin/bash
# model + rules + support at thr 0.5/0.7/0.9 for each classifier seed (preds in cv_seeds/s<N>/graph_42x_cvs_base_preds.csv)
# usage: ./run_seed_assembly.sh "0 1 2 3"   (seed 0 = cv_results_42x70/graph_42x_cvs_base_preds.csv)
set -e
SEEDS=${1:-"0 1 2 3"}
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; G=genome.fasta; D=assembly_42x_seeds
mkdir -p $D
for s in $SEEDS; do
  P=cv_seeds/s$s/graph_42x_cvs_base_preds.csv; [ $s = 0 ] && P=cv_results_42x70/graph_42x_cvs_base_preds.csv
  [ -s $P ] || { echo "missing $P"; exit 1; }
  for t in 0.5 0.7 0.9; do
    [ -s $D/s${s}_t$t.fa ] || python repeat_aware_walker.py --unitigs $U --preds $P --mode pred --thr $t --min-len 64 \
      --with-heuristic --cov-ratio 2 --support $S --support-frac 0 --out $D/s${s}_t$t.fa | tail -2 | head -1
  done
done
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
python aggregate_seed_assembly.py --report $D/quast/report.tsv
