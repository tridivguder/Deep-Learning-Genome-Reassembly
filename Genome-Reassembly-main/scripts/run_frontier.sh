#!/bin/bash
# Full N50-vs-misassembly frontier for several classifiers (model + rules + read support), thresholds spanning each model's range.
# Run in tmux: ~25 min.  usage: ./run_frontier.sh
set -e
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; G=genome.fasta; D=assembly_42x_frontier
mkdir -p $D
declare -A PRED=( [sage]=cv_results_42x70/graph_42x_cvs_base_preds.csv [sagecnn]=cv_results_42x70/graph_42x_cvs_base_cnn_preds.csv
                  [gbm]=cv_gbm/gbm_nohomology_preds.csv [gbmh]=cv_gbm/gbm_homology_preds.csv )
for m in sage sagecnn gbm gbmh; do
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
