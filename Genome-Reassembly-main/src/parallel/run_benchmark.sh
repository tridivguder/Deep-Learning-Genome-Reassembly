#!/bin/bash
# run_benchmark.sh -- strong-scaling benchmark of kmer_count (and, if installed, KMC)
#
# Usage:   ./run_benchmark.sh reads.fastq [k] [log2cap] [repeats] ["thread list"]
# Example: ./run_benchmark.sh bench_400k.fastq 21 26 3 "1 2 4 8"
#
# Writes bench_results.csv (one line per run) and, if KMC is on the PATH,
# kmc_times.csv. Close other heavy programs first (and do NOT run this while a
# training job is running: the timings would be contaminated).
set -e
FASTQ=$1
K=${2:-21}
CAP=${3:-26}
REP=${4:-3}
THREADS=${5:-"1 2 4 8"}
[ -f "$FASTQ" ] || { echo "usage: $0 reads.fastq [k] [log2cap] [repeats] [\"thread list\"]"; exit 1; }
[ -x ./kmer_count ] || { echo "build first: gcc -O3 -march=native -fopenmp -o kmer_count kmer_count.c"; exit 1; }

# pin threads to cores: less run-to-run noise
export OMP_PROC_BIND=true
export OMP_PLACES=cores

OUT=bench_results.csv
./kmer_count --csv-header > $OUT
echo "warming the file cache..."
cat "$FASTQ" > /dev/null

for rep in $(seq "$REP"); do
  echo "=== repetition $rep of $REP ==="
  ./kmer_count --strategy serial --k "$K" --log2cap "$CAP" --csv "$FASTQ" >> $OUT
  for T in $THREADS; do
    for st in shared private partitioned; do
      ./kmer_count --strategy $st --threads "$T" --k "$K" --log2cap "$CAP" --csv "$FASTQ" >> $OUT
      echo "  $st T=$T done"
    done
    # scheduling comparison for the shared-table strategy
    ./kmer_count --strategy shared --schedule static --threads "$T" --k "$K" --log2cap "$CAP" --csv "$FASTQ" >> $OUT
    echo "  shared (static schedule) T=$T done"
    # optional extra strategies (default: none, so the default run is unchanged), e.g.
    #   EXTRA_STRATEGIES="partitioned2 partitioned2+oio shared+oio private+oio" ./run_benchmark.sh ...
    # a "+oio" suffix adds --overlap-io; "serial+oio" is run once per repetition (at the first T)
    for es in $EXTRA_STRATEGIES; do
      base=${es%+oio}; flag=""
      [ "$base" != "$es" ] && flag="--overlap-io"
      if [ "$base" = serial ]; then
        [ "$T" = "$(echo $THREADS | cut -d' ' -f1)" ] || continue
        ./kmer_count --strategy serial $flag --k "$K" --log2cap "$CAP" --csv "$FASTQ" >> $OUT
      else
        ./kmer_count --strategy "$base" $flag --threads "$T" --k "$K" --log2cap "$CAP" --csv "$FASTQ" >> $OUT
      fi
      echo "  $es T=$T done"
    done
  done
done
echo "wrote $OUT ($(($(wc -l < $OUT) - 1)) runs)"

if command -v kmc > /dev/null 2>&1; then
  echo "threads,seconds" > kmc_times.csv
  mkdir -p tmp_bench
  for rep in $(seq "$REP"); do
    for T in $THREADS; do
      s=$(date +%s.%N)
      kmc -k"$K" -t"$T" -m4 -ci1 -cs65535 -fq "$FASTQ" kmc_bench tmp_bench > /dev/null 2>&1
      e=$(date +%s.%N)
      echo "$T,$(echo "$e - $s" | bc -l)" >> kmc_times.csv
      rm -f kmc_bench.kmc_pre kmc_bench.kmc_suf
    done
  done
  echo "wrote kmc_times.csv"
else
  echo "(KMC not found on PATH: skipping the reference comparison)"
fi
