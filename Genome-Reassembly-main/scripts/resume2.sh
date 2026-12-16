#!/bin/bash
# SUPERSEDED by resume_xfer.sh (superset). Kept for reference.
cd ~/work
G=genome.fasta; T="0.3 0.5 0.7 0.9"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate quast
if [ ! -f tradeoff_indepth7/quast/report.tsv ]; then
  rm -rf tradeoff_indepth7/quast
  quast.py tradeoff_indepth7/*.fa -r $G --min-contig 100 --threads 2 --fast -o tradeoff_indepth7/quast > tradeoff_indepth7/quast_stdout.txt 2>&1
fi
conda activate gnn
for V in raw norm; do
  [ -f tradeoff_xfer7_$V/quast/report.tsv ] || OUT=tradeoff_xfer7_$V ./run_tradeoff.sh reads.unitigs.fa cv_results/graph_7x_cov70_xfer_graph_21x_${V}_base_preds.csv $G "$T"
done
echo ALL DONE
