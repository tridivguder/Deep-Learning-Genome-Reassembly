#!/bin/bash
set -eo pipefail
cd ~/work
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate metamic
T=4
C=megahit_42x/final.contigs.fa
O=metamic42
mkdir -p $O
[ -f $C.bwt ] || bwa index $C
if [ ! -f $O/aln.bam ]; then
  echo "[$(date +%T)] mapping"
  bwa mem -a -t $T $C work42/frag_1.fastq work42/frag_2.fastq | samtools view -h -q 10 -m 50 -F 4 -b | samtools sort -@ 2 -m 1G -T $O/sorttmp > $O/aln.tmp.bam
  mv $O/aln.tmp.bam $O/aln.bam
fi
[ -f $O/aln.bam.bai ] || samtools index $O/aln.bam
samtools faidx $C
awk '$2>=5000{print $1"\t0\t"$2}' $C.fai > $O/long.bed
if [ ! -f $O/pileup.done ]; then
  echo "[$(date +%T)] pileup"
  samtools mpileup -C 50 -A -l $O/long.bed -f $C $O/aln.bam | awk '$3 != "N"' > $O/pileup.out
  touch $O/pileup.done
fi
echo "[$(date +%T)] extract_feature"
metaMIC extract_feature --bam $O/aln.bam -c $C -o $O --pileup $O/pileup.out -m meta -t $T
echo "[$(date +%T)] predict"
metaMIC predict -c $C -o $O -a MEGAHIT -m meta
echo ALL DONE
