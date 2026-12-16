#!/bin/bash
# PATCH for run_frontier.sh (re-runs QUAST over the frontier folder). Kept for reference.
# adds the link-label classifiers (GBM without / with homology) to the frontier directory and re-runs QUAST + summary. ~15 min.
set -e
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; G=genome.fasta; D=assembly_42x_frontier
declare -A PRED=( [linkgbm]=cv_gbm/linkgbm_preds.csv [linkgbmh]=cv_gbm/linkgbmh_preds.csv )
for m in linkgbm linkgbmh; do
  for t in 0.1 0.3 0.5 0.7 0.9 0.97 0.99; do
    f=$D/${m}_t$t.fa
    [ -s $f ] || python repeat_aware_walker.py --unitigs $U --preds ${PRED[$m]} --mode pred --thr $t --min-len 64 --with-heuristic \
      --cov-ratio 2 --support $S --support-frac 0 --out $f > $D/${m}_t$t.log
  done
  echo "$m done"
done
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
python frontier_summary.py --report $D/quast/report.tsv --out $D
