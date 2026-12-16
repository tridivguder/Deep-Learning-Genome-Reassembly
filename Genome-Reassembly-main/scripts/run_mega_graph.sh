#!/bin/bash
# Build the cleaned-graph version of the pipeline: MEGAHIT k=31 contigs (tips removed, bubbles merged) as the node set.
# Run in ~/work inside tmux (gnn env active). ~20 min. Output: work_mega/, graph_mega/, links_mega.csv, link_support_mega.csv
set -e
export PATH=$PATH:~/miniforge3/bin
source "$(conda info --base)/etc/profile.d/conda.sh"
mkdir -p work_mega
if [ ! -s megahit_k31_all/final.contigs.fa ]; then
  echo "== 1/6 MEGAHIT k=31, abundance 4, keeping short contigs (they are graph nodes)"
  conda activate mega
  rm -rf megahit_k31_all
  megahit -1 work42/frag_1.fastq -2 work42/frag_2.fastq -t 8 -m 6e9 --k-list 31 --min-count 4 --min-contig-len 32 -o megahit_k31_all
  conda activate gnn
fi
U=work_mega/mega31.unitigs.fa
echo "== 2/6 contigs -> unitig-style FASTA with links"
python megahit_to_unitigs.py --contigs megahit_k31_all/final.contigs.fa --out $U
echo "== 3/6 align to the reference (same minimap2 options as the 42x labels)"
OPTS=$(cat work42/preset.txt)
minimap2 $OPTS -t 8 genome.fasta $U > work_mega/mega31_vs_ref.paf 2> work_mega/minimap2.log
ls -lh work_mega/mega31_vs_ref.paf
echo "== 4/6 graph + labels (min-cov 0.7, as graph_42x_cov70)"
python build_graph_and_labels.py --unitigs $U --paf work_mega/mega31_vs_ref.paf --rmsk rmsk_chr14.txt --min-cov 0.7 --out-dir graph_mega
echo "== 5/6 link labels"
python label_links.py --unitigs $U --paf work_mega/mega31_vs_ref.paf --out links_mega.csv
echo "== 6/6 read support"
[ -x read_support ] || gcc -O3 -march=native -o read_support read_support.c
cat work42/frag_1.fastq work42/frag_2.fastq | python read_support_features.py --unitigs $U --reads - --links links_mega.csv --out link_support_mega.csv
echo MEGA GRAPH DONE
