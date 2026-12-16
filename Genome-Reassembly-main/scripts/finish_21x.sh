#!/bin/bash
# finish the 21x run after the interruption: transfer FASTAs from the saved candidates, then QUAST on everything. ~20 min. Run inside tmux.
set -e
D=assembly_break_ml_21x
[ -s $D/candidates_scored.csv ] || { echo "missing $D/candidates_scored.csv"; exit 1; }
cp megahit_21x/final.contigs.fa $D/mh_raw.fa
python xfer_cut.py --contigs megahit_21x/final.contigs.fa --cand $D/candidates_scored.csv --train-cand assembly_break_ml2/candidates_scored.csv --out-dir $D
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r genome.fasta --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
column -t -s$'\t' $D/quast/report.tsv | grep -E "^(Assembly|# contigs  |N50|NGA50|# misassemblies|Genome fraction)"
