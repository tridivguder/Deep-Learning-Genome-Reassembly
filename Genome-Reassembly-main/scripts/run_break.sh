#!/bin/bash
# Break MEGAHIT multi-k contigs where read support vanishes; score with QUAST. ~15-25 min. Run in tmux (gnn env).
set -e
C=megahit_42x/final.contigs.fa; D=assembly_break; G=genome.fasta
[ -s $C ] || { echo "missing $C"; exit 1; }
[ -x read_support ] || gcc -O3 -march=native -o read_support read_support.c
mkdir -p $D; cp $C $D/mh_raw.fa
if [ ! -s windows_mh_w64.csv ]; then
  echo "== scan: 64 bp windows every 16 bp against all 36.5M reads"
  cat work42/frag_1.fastq work42/frag_2.fastq | python contig_window_support.py --contigs $C --out windows_mh_w64.csv --w 64 --step 16
fi
echo "== variants"
for v in "0 1" "0 2" "1 1" "2 1" "3 1"; do set -- $v
  python break_contigs.py --contigs $C --windows windows_mh_w64.csv --min-count $1 --min-run $2 --w 64 --out $D/brk_c$1_r$2.fa
done
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r $G --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
column -t -s$'\t' $D/quast/report.tsv | grep -E "^(Assembly|# contigs  |N50|NGA50|# misassemblies|Genome fraction|Largest contig)"
