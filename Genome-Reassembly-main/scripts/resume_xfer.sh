#!/bin/bash
cd ~/work
G=genome.fasta; T="0.3 0.5 0.7 0.9"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate quast
q() { [ -f $1/quast/report.tsv ] || { rm -rf $1/quast; quast.py $1/*.fa -r $G --min-contig 100 --threads 2 --fast -o $1/quast > $1/quast_stdout.txt 2>&1; }; }
q tradeoff_xfer42_norm
conda activate gnn
for spec in "tradeoff_indepth7 reads.unitigs.fa cv_results/graph_7x_cov70_cv_base_preds.csv" \
            "tradeoff_xfer7_raw reads.unitigs.fa cv_results/graph_7x_cov70_xfer_graph_21x_raw_base_preds.csv" \
            "tradeoff_xfer7_norm reads.unitigs.fa cv_results/graph_7x_cov70_xfer_graph_21x_norm_base_preds.csv"; do
  set -- $spec
  [ -f $1/quast/report.tsv ] || OUT=$1 ./run_tradeoff.sh $2 $3 $G "$T"
done
echo ALL DONE
