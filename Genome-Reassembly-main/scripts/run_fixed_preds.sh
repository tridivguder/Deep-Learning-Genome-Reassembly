#!/bin/bash
# run_fixed_preds.sh -- retrain MLP, GCN, GraphSAGE and GAT on the fixed split (seed 0) and SAVE the test-split
# predictions, so full_metrics.py can give accuracy / precision / recall / F1 / ROC / AUPRC for all four.
# Quick models first for both graphs, then the slow GAT runs (hours; run nothing else meanwhile).
# Usage (gnn env, from ~/work):  ./run_fixed_preds.sh      ->  gnn_preds/*.json and gnn_preds/*_testpreds.csv
set -e
G21=${G21:-graph_21x}; G7=${G7:-graph_7x_cov70}
O=gnn_preds; mkdir -p $O
COMMON="--seed 0 --epochs 300 --patience 30 --out-dir $O --save-preds"
for g in $G21 $G7; do
  for m in mlp gcn sage; do
    echo "=== $g $m ==="; python train_gnn.py --graph-dir $g --model $m --hidden 64 $COMMON 2>&1 | tail -4
  done
done
for g in $G21 $G7; do
  echo "=== $g gat (slow) ==="; python train_gnn.py --graph-dir $g --model gat --hidden 32 --heads 2 $COMMON 2>&1 | tee $O/log_${g}_gat.txt | tail -4
done
echo FIXED PREDS DONE
