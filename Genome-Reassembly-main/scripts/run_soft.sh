#!/bin/bash
# Soft crossing: flagged repeats (prob>=0.5) are blocked only if prob>=hard-thr; otherwise walkable under strict read support.
set -e
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; G=genome.fasta; D=assembly_42x_soft
P=cv_results_42x70/graph_42x_cvs_base_preds.csv
mkdir -p $D
W="python repeat_aware_walker.py --unitigs $U --preds $P --mode pred --thr 0.5 --min-len 64 --with-heuristic --cov-ratio 2 --support $S --support-frac 0"
for h in 0.7 0.9 0.99; do for f in 0.2 0.5; do
  $W --hard-thr $h --soft-frac $f --out $D/soft_h${h}_f${f}.fa | tail -2
done; done
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
cd $D/quast && column -t -s$'\t' report.tsv | grep -E "^(Assembly|# misassemblies|N50|NGA50|Genome fraction|# contigs  )"
