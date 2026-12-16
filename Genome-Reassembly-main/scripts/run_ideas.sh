#!/bin/bash
# (A) seed-ensemble predictions, (B) decision-only blocking. model + rules + support, thr 0.5/0.7/0.9.
set -e
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; G=genome.fasta; D=assembly_42x_ideas
mkdir -p $D
P0=cv_results_42x70/graph_42x_cvs_base_preds.csv
python ensemble_preds.py $D/ens_preds.csv $P0 cv_seeds/s1/graph_42x_cvs_base_preds.csv cv_seeds/s2/graph_42x_cvs_base_preds.csv cv_seeds/s3/graph_42x_cvs_base_preds.csv
W="python repeat_aware_walker.py --unitigs $U --mode pred --min-len 64 --with-heuristic --cov-ratio 2 --support $S --support-frac 0"
for t in 0.5 0.7 0.9; do
  $W --preds $D/ens_preds.csv --thr $t --out $D/ens_t$t.fa | tail -2 | head -1
  $W --preds $P0 --thr $t --decision-only --out $D/dec_t$t.fa | grep -E "decision-only|mode pred"
  $W --preds $D/ens_preds.csv --thr $t --decision-only --out $D/ensdec_t$t.fa | tail -2 | head -1
done
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
cd $D/quast && column -t -s$'\t' report.tsv | grep -E "^(Assembly|# misassemblies|N50|NGA50|Genome fraction)"
