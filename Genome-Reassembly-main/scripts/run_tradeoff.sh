#!/bin/bash
# run_tradeoff.sh -- misassemblies-vs-contiguity trade-off for several repeat thresholds,
# each compared with coverage-based and random blocking of the SAME number of nodes.
#
# Usage:  ./run_tradeoff.sh unitigs.fa cv_results/graph_21x_cv_all_preds.csv genome.fasta ["0.3 0.5 0.7 0.9"]
# Run it from the gnn environment (needs numpy/pandas). It switches to the quast environment
# by itself for the QUAST step. Set SKIP_QUAST=1 to only build the contigs.
# Output (folder $OUT, default "tradeoff"; set OUT=tradeoff_mlp to keep runs apart): $OUT/*.fa, $OUT/joins.csv, $OUT/quast/report.tsv, then run
#         python summarize_tradeoff.py   (works in either environment)
set -e
U=$1; P=$2; G=$3; THR=${4:-"0.3 0.5 0.7 0.9"}
[ -f "$U" ] && [ -f "$P" ] && [ -f "$G" ] || { echo "usage: $0 unitigs.fa preds.csv genome.fasta [\"thresholds\"]"; exit 1; }
OUT=${OUT:-tradeoff}
HERE=$(cd "$(dirname "$0")" && pwd)
W="python $HERE/repeat_aware_walker.py"
mkdir -p $OUT
echo "name,joins,blocked" > $OUT/joins.csv

joins_of()   { grep -oP '[0-9,]+(?= joins)' "$1" | tr -d ','; }
blocked_of() { grep -oP '^[0-9,]+(?= nodes)' "$1" | tr -d ','; }

$W --unitigs "$U" --mode greedy --out $OUT/greedy.fa > $OUT/log_greedy.txt
echo "greedy,$(joins_of $OUT/log_greedy.txt),0" >> $OUT/joins.csv
echo "greedy done"

# stronger NON-model baselines: mutual-best neighbour, and a coverage-ratio rule (join only when the
# two unitigs have similar k-mer coverage, the usual sign that a join does not cross a repeat boundary)
$W --unitigs "$U" --mode mutual --out $OUT/mutual_t0.fa > $OUT/log_mutual_t0.txt
echo "mutual_t0,$(joins_of $OUT/log_mutual_t0.txt),0" >> $OUT/joins.csv
for R in 1.5 2 3; do
  rtag=$(echo "$R" | tr -d .)
  for m in covratio heuristic; do
    $W --unitigs "$U" --mode $m --cov-ratio "$R" --out $OUT/${m}_t$rtag.fa > $OUT/log_${m}_t$rtag.txt
    echo "${m}_t$rtag,$(joins_of $OUT/log_${m}_t$rtag.txt),0" >> $OUT/joins.csv
  done
done
echo "heuristic baselines done"

for t in $THR; do
  tag=$(echo "$t" | tr -d .)
  $W --unitigs "$U" --preds "$P" --mode pred --thr "$t" --min-len 64 --out $OUT/pred_t$tag.fa > $OUT/log_pred_t$tag.txt
  n=$(blocked_of $OUT/log_pred_t$tag.txt)
  echo "pred_t$tag,$(joins_of $OUT/log_pred_t$tag.txt),$n" >> $OUT/joins.csv
  for m in cov random; do
    $W --unitigs "$U" --mode $m --n-block "$n" --min-len 64 --out $OUT/${m}_t$tag.fa > $OUT/log_${m}_t$tag.txt
    echo "${m}_t$tag,$(joins_of $OUT/log_${m}_t$tag.txt),$n" >> $OUT/joins.csv
  done
  # model (and a random control) COMBINED with the mutual-best + coverage-ratio rules (ratio 2)
  $W --unitigs "$U" --preds "$P" --mode pred --thr "$t" --min-len 64 --with-heuristic --cov-ratio 2 --out $OUT/predh_t$tag.fa > $OUT/log_predh_t$tag.txt
  echo "predh_t$tag,$(joins_of $OUT/log_predh_t$tag.txt),$n" >> $OUT/joins.csv
  $W --unitigs "$U" --mode random --n-block "$n" --min-len 64 --with-heuristic --cov-ratio 2 --out $OUT/randomh_t$tag.fa > $OUT/log_randomh_t$tag.txt
  echo "randomh_t$tag,$(joins_of $OUT/log_randomh_t$tag.txt),$n" >> $OUT/joins.csv
  echo "threshold $t done (blocked $n nodes)"
done

if [ -n "$SKIP_QUAST" ]; then echo "contigs built; QUAST skipped"; exit 0; fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate quast
quast.py $OUT/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $OUT/quast > $OUT/quast_stdout.txt 2>&1
echo "QUAST finished: $OUT/quast/report.tsv"
