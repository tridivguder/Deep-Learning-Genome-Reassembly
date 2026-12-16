#!/bin/bash
# model + rules + support at thr 0.5/0.7/0.9 using the gradient-boosting + homology predictions
set -e
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; G=genome.fasta; D=assembly_42x_gbm
P=${1:-cv_gbm/gbm_homology_preds.csv}
mkdir -p $D
for t in 0.5 0.7 0.9; do
  python repeat_aware_walker.py --unitigs $U --preds $P --mode pred --thr $t --min-len 64 --with-heuristic --cov-ratio 2 \
    --support $S --support-frac 0 --out $D/gbmh_t$t.fa | tail -2 | head -1
done
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
cd $D/quast && column -t -s$'\t' report.tsv | grep -E "^(Assembly|# misassemblies|N50|NGA50|Genome fraction)"
