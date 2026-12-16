#!/bin/bash
# Learned breakpoint classifier on MEGAHIT multi-k contigs: candidates from read support, features, grouped CV, cut at several thresholds, QUAST.
# Run in tmux (gnn env, minimap2 on PATH via miniforge). ~25 min. Needs windows_mh_w64.csv and assembly_break/ from run_break.sh.
set -e
export PATH=$PATH:~/miniforge3/bin
D=${OUT:-assembly_break_ml2}; G=genome.fasta
mkdir -p $D
python cut_ml.py --contigs megahit_42x/final.contigs.fa --windows windows_mh_w64.csv --genome $G --out-dir $D 2>&1 | tee $D/cut_ml.log
cp assembly_break/mh_raw.fa assembly_break/brk_c0_r1.fa assembly_break/brk_c0_r2.fa assembly_break/brk_c1_r1.fa $D/
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r $G --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
column -t -s$'\t' $D/quast/report.tsv | grep -E "^(Assembly|# contigs  |N50|NGA50|# misassemblies|Genome fraction)"
