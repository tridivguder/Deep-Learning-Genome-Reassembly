#!/bin/bash
# SUPERSEDED: overlaps resume_xfer.sh / run_transfer_assembly.sh. Kept for reference.
cd ~/work
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate gnn
[ -f tradeoff_xfer7_norm/randomh_t09.fa ] || SKIP_QUAST=1 OUT=tradeoff_xfer7_norm ./run_tradeoff.sh reads.unitigs.fa cv_results/graph_7x_cov70_xfer_graph_21x_norm_base_preds.csv genome.fasta "0.3 0.5 0.7 0.9"
conda activate quast
for d in tradeoff_xfer7_raw tradeoff_xfer7_norm; do
  [ -f $d/quast/report.tsv ] && continue
  rm -rf $d/quast
  quast.py $d/greedy.fa $d/heuristic_t2.fa $d/pred_t0*.fa $d/predh_t0*.fa -r genome.fasta --min-contig 100 --threads 1 --fast -o $d/quast > $d/quast_stdout.txt 2>&1
done
echo ALL DONE
