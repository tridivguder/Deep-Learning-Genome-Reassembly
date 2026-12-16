#!/bin/bash
# SUPERSEDED by run_transfer_assembly.sh (same steps, skip-if-done). Kept for reference.
cd ~/work
G=genome.fasta; T="0.3 0.5 0.7 0.9"
for V in raw norm; do
  OUT=tradeoff_xfer42_$V ./run_tradeoff.sh graph_42x/reads42.unitigs.fa cv_results/graph_42x_cov70_xfer_graph_21x_${V}_base_preds.csv $G "$T"
done
OUT=tradeoff_indepth7 ./run_tradeoff.sh reads.unitigs.fa cv_results/graph_7x_cov70_cv_base_preds.csv $G "$T"
for V in raw norm; do
  OUT=tradeoff_xfer7_$V ./run_tradeoff.sh reads.unitigs.fa cv_results/graph_7x_cov70_xfer_graph_21x_${V}_base_preds.csv $G "$T"
done
echo ALL DONE
