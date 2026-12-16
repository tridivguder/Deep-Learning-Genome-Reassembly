#!/bin/bash
# demo.sh -- one-minute live demo of the parallel k-mer counter
#
# Usage:   ./demo.sh reads.fastq [max_threads]
# Example: ./demo.sh sub_1.fastq 8
#
# Counts canonical 21-mers in the first 100,000 reads with the serial program and
# with the OpenMP strategies, then prints speedups and checks that all runs gave
# exactly the same counts (identical checksum).
set -e
IN=${1:?usage: ./demo.sh reads.fastq [max_threads]}
MAXT=${2:-8}
[ -x ./kmer_count ] || gcc -O3 -march=native -fopenmp -o kmer_count kmer_count.c
head -n 400000 "$IN" > demo_input.fastq        # 100,000 reads
export OMP_PROC_BIND=true OMP_PLACES=cores
TMP=$(mktemp)
./kmer_count --csv-header > "$TMP"
run() { ./kmer_count --csv --k 21 --log2cap 24 "$@" demo_input.fastq >> "$TMP"; }

echo "Counting 21-mers in 100,000 reads on $(nproc) hardware threads..."
run --strategy serial
for T in 2 4 8; do
  [ "$T" -le "$MAXT" ] && run --strategy shared --threads "$T"
done
run --strategy private --threads "$MAXT"
run --strategy partitioned --threads "$MAXT"

echo
awk -F, 'NR==2 { ts = $14 }
         NR>1  { printf "%-12s %2d thread(s)  total %6.2f s   speedup %5.2fx   load imbalance %.2f   checksum %s\n",
                        $1, $3, $14, ts/$14, $15, $9 }' "$TMP"
echo
N=$(tail -n +2 "$TMP" | cut -d, -f9 | sort -u | wc -l)
if [ "$N" -eq 1 ]; then
  echo "CORRECT: every strategy and thread count produced identical k-mer counts."
else
  echo "MISMATCH: the strategies disagree -- do not trust these results."
fi
rm -f "$TMP" demo_input.fastq
