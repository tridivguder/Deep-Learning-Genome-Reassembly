#!/bin/bash
# run_seeds.sh -- repeat the random + mutual-best/ratio control with several seeds (error bars).
# Usage: OUT=tradeoff_v2 ./run_seeds.sh unitigs.fa genome.fasta ["1 2 3 4"]
# Needs OUT/joins.csv from run_tradeoff.sh (reads the 'blocked' count of each pred_tXX). Run from gnn env.
set -e
U=$1; G=$2; SEEDS=${3:-"1 2 3 4"}
OUT=${OUT:-tradeoff}
[ -f "$U" ] && [ -f "$G" ] && [ -f "$OUT/joins.csv" ] || { echo "usage: OUT=dir $0 unitigs.fa genome.fasta [\"seeds\"]"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p $OUT/seeds
echo "name,threshold,seed,joins,blocked" > $OUT/seeds/joins_seeds.csv
joins_of() { grep -oP '[0-9,]+(?= joins)' "$1" | tr -d ','; }
grep '^pred_t' $OUT/joins.csv | while IFS=, read name joins n; do
  tag=${name#pred_t}
  for s in $SEEDS; do
    f=$OUT/seeds/randomh_t${tag}_s$s
    python $HERE/repeat_aware_walker.py --unitigs "$U" --mode random --n-block "$n" --min-len 64 \
      --with-heuristic --cov-ratio 2 --seed $s --out $f.fa > $f.log
    echo "randomh_t${tag}_s$s,$tag,$s,$(joins_of $f.log),$n" >> $OUT/seeds/joins_seeds.csv
  done
  echo "threshold $tag done"
done
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate quast
quast.py $OUT/seeds/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $OUT/seeds/quast > $OUT/seeds/quast_stdout.txt 2>&1
python $HERE/aggregate_seeds.py --dir $OUT
