#!/bin/bash
# SUPERSEDED: run_tradeoff.sh now writes predh_/randomh_ rows. Kept for reference.
# run_combos.sh -- add "model + mutual-best/coverage-ratio" assemblies (and a random + same-rules control)
# to an EXISTING sweep folder made by run_tradeoff.sh, without redoing the old assemblies.
#
# Usage:  OUT=tradeoff_v2 ./run_combos.sh unitigs.fa cv_results/graph_21x_cv_all_preds.csv genome.fasta [ratio]
# Needs OUT/joins.csv (blocked counts) from the earlier run. Run from the gnn environment.
# Then: conda activate quast && python summarize_tradeoff.py --dir $OUT
set -e
U=$1; P=$2; G=$3; R=${4:-2}
OUT=${OUT:?set OUT=<existing sweep folder>}
[ -f "$OUT/joins.csv" ] && [ -f "$U" ] && [ -f "$P" ] && [ -f "$G" ] || { echo "usage: OUT=folder $0 unitigs.fa preds.csv genome.fasta [ratio]"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
W="python $HERE/repeat_aware_walker.py"
joins_of() { grep -oP '[0-9,]+(?= joins)' "$1" | tr -d ','; }
mkdir -p $OUT/combo
# thresholds and blocked counts come from the existing pred_tXX rows
grep '^pred_t' $OUT/joins.csv | while IFS=, read name joins blocked; do
  tag=${name#pred_t}
  thr=$(python3 -c "t='$tag'; print(t if t.startswith('0.') else '0.'+t[1:] if t.startswith('0') else t)")
  $W --unitigs "$U" --preds "$P" --mode pred --thr "$thr" --min-len 64 --with-heuristic --cov-ratio $R --out $OUT/combo/predh_t$tag.fa > $OUT/combo/log_predh_t$tag.txt
  echo "predh_t$tag,$(joins_of $OUT/combo/log_predh_t$tag.txt),$blocked" >> $OUT/joins.csv
  $W --unitigs "$U" --mode random --n-block "$blocked" --min-len 64 --with-heuristic --cov-ratio $R --out $OUT/combo/randomh_t$tag.fa > $OUT/combo/log_randomh_t$tag.txt
  echo "randomh_t$tag,$(joins_of $OUT/combo/log_randomh_t$tag.txt),$blocked" >> $OUT/joins.csv
  echo "threshold $thr done"
done
if [ -n "$SKIP_QUAST" ]; then echo "contigs built; QUAST skipped"; exit 0; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate quast
quast.py $OUT/combo/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $OUT/quast_combo > $OUT/quast_combo_stdout.txt 2>&1
echo "QUAST finished: $OUT/quast_combo/report.tsv"
