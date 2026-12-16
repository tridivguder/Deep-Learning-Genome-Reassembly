#!/bin/bash
# run_42x_bcalm.sh -- step 1 of the 42x build: BCALM2 unitigs from the full chr14 library (both mates).
# Run in ~/work inside tmux (long job). Output: work42/reads42.unitigs.fa
# Settings as the 21x build (k = 31); min abundance scaled with depth: 7x -> 2, 21x -> 3, 42x -> 4 (override: ABUN=3).
set -e
ABUN=${ABUN:-4}; MEM=${MEM:-5000}; CORES=${CORES:-$(nproc)}
mkdir -p work42 && cd work42
for m in 1 2; do
  [ -s frag_$m.fastq ] || { echo "copying frag_$m.fastq from D: to the Linux disk (faster than reading via /mnt/d)"; cp /mnt/d/DL/frag_$m.fastq .; }
done
printf "frag_1.fastq\nfrag_2.fastq\n" > files42.txt
echo "reads per file: $(( $(wc -l < frag_1.fastq) / 4 ))"
date; echo "BCALM2 k=31 abundance-min=$ABUN max-memory=${MEM}MB cores=$CORES"
/usr/bin/time -v bcalm -in files42.txt -kmer-size 31 -abundance-min $ABUN -nb-cores $CORES -max-memory $MEM -out reads42 2>&1 | tail -25
date
ls -lh reads42.unitigs.fa
echo "unitigs: $(grep -c '^>' reads42.unitigs.fa)"
echo BCALM42 DONE
