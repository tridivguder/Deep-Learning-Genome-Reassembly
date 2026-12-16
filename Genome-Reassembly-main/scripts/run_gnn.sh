#!/bin/bash
# SUPERSEDED by run_fixed_preds.sh (seeded, saves predictions). Kept for reference.
# 7x graph first (the run that was interrupted)
for m in mlp gcn sage; do
  python train_gnn.py --graph-dir graph_7x_cov70 --model $m --epochs 300 --patience 30
done
# 21x: longer runs, since GCN and SAGE had not converged at 100 epochs
for m in gcn sage; do
  python train_gnn.py --graph-dir graph_21x --model $m --epochs 300 --patience 30
done
# GAT last, with a smaller footprint so it is not killed
for g in graph_7x_cov70 graph_21x; do
  python train_gnn.py --graph-dir $g --model gat --hidden 32 --heads 2 --epochs 300 --patience 30
done
