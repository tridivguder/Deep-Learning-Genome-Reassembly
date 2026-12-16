#!/bin/bash
# Same pipeline at 21x (every 2nd pair): MEGAHIT multi-k, read-support windows, learned cuts, plus transfer from the 42x model. ~1.5 h. tmux, gnn env.
set -e
export PATH=$PATH:~/miniforge3/bin
source "$(conda info --base)/etc/profile.d/conda.sh"
R1=sub21_1.fastq; R2=sub21_2.fastq; G=genome.fasta; D=assembly_break_ml_21x
[ -s $R1 ] && [ -s $R2 ] || { echo "missing $R1 / $R2"; exit 1; }
mkdir -p $D
if [ ! -s megahit_21x/final.contigs.fa ]; then
  echo "== 1/4 MEGAHIT multi-k on the 21x reads"
  conda activate mega; rm -rf megahit_21x
  megahit -1 $R1 -2 $R2 -t 8 -m 6e9 --min-contig-len 100 -o megahit_21x
  conda activate gnn
fi
if [ ! -s windows_mh21_w64.csv ]; then
  echo "== 2/4 read-support windows"
  cat $R1 $R2 | python contig_window_support.py --contigs megahit_21x/final.contigs.fa --out windows_mh21_w64.csv --w 64 --step 16
fi
echo "== 3/4 learned cuts (CV at 21x + transfer from 42x)"
python cut_ml.py --contigs megahit_21x/final.contigs.fa --windows windows_mh21_w64.csv --genome $G --out-dir $D \
  --train-cand assembly_break_ml2/candidates_scored.csv 2>&1 | tee $D/cut_ml.log
cp megahit_21x/final.contigs.fa $D/mh_raw.fa
echo "== 4/4 QUAST"
conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r $G --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
column -t -s$'\t' $D/quast/report.tsv | grep -E "^(Assembly|# contigs  |N50|NGA50|# misassemblies|Genome fraction)"
