"""
block_cv_predictions.py

Honest repeat/unique predictions for EVERY node of the graph, for use in the
assembly-level test.

Why: in train_gnn.py the model is trained on 60% of the chromosome (blocks), so
its predictions on those nodes are fitted to their labels and cannot be used to
judge assembly. Here the chromosome is cut into 5 groups of genomic blocks
(block index = (ref_pos // block_size) % 5, the same rule as the original
split). For each fold f:
    test  = labelled nodes in blocks of group f   (held out: predictions kept)
    val   = labelled nodes in group (f-1) % 5     (early stopping only)
    train = the other three groups
The final probability of a node is the one from the model that never saw its
block's labels. Nodes without a genomic position (short or unmapped unitigs)
get the mean over the 5 models: they carry no label, so nothing leaks.

Only reference-free features go into the model (labels and positions are used
for the split and the loss only), exactly as in train_gnn.py.

Usage
  python block_cv_predictions.py --graph-dir graph_21x                  # all features
  python block_cv_predictions.py --graph-dir graph_21x --features base  # 7 features only

Output (in --out-dir, default cv_results):
  <graph>_cv_<features>_preds.csv    id, prob, label, fold, label_src
  <graph>_cv_<features>_summary.json per-fold and pooled test metrics
Needs: torch, torch_geometric, pandas, scikit-learn
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import matthews_corrcoef, roc_auc_score

from seq_composition_and_breakdown import get_composition, metrics_at, train_one
from train_gnn import load_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-dir", required=True)
    ap.add_argument("--features", default="all", choices=["all", "base"],
                    help="all = 7 base features + 3-mer composition (best model); base = 7 only")
    ap.add_argument("--model", default="sage", choices=["sage", "mlp"],
                    help="sage = uses the graph; mlp = same features, no graph (the control)")
    ap.add_argument("--fasta", default="", help="unitig FASTA, only needed if the composition cache is missing")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--block-size", type=int, default=5_000_000)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="cv_results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    graph = os.path.basename(os.path.normpath(args.graph_dir))

    x, ei, y, _ = load_graph(args.graph_dir)
    if args.features == "all":
        comp = get_composition(args.graph_dir, args.fasta, args.k)
        comp = (comp - comp.mean(0)) / (comp.std(0) + 1e-6)
        x = torch.cat([x, torch.tensor(comp)], dim=1)

    labs = pd.read_csv(os.path.join(args.graph_dir, "nodes_labels.csv"), low_memory=False)
    ids = pd.read_csv(os.path.join(args.graph_dir, "nodes_features.csv"), usecols=["id"])["id"].values
    labs = labs.set_index("id").loc[ids].reset_index()
    pos = labs["ref_pos"].values.astype(np.int64)
    fold = np.where(pos >= 0, (pos // args.block_size) % args.folds, -1)
    ok = ((y == 0) | (y == 1)) & (fold >= 0)
    print(f"Graph: {x.shape[0]:,} nodes, {x.shape[1]} features; labelled nodes with a position: {ok.sum():,}")
    print("labelled nodes per fold:", np.bincount(fold[ok], minlength=args.folds).tolist())

    prob_fold = np.zeros((args.folds, len(y)), dtype=np.float32)
    per_fold = []
    for f in range(args.folds):
        v = (f - 1) % args.folds
        split = np.full(len(y), -1, dtype=np.int64)
        split[ok & (fold == f)] = 2
        split[ok & (fold == v)] = 1
        split[ok & (fold != f) & (fold != v)] = 0
        print(f"\n[fold {f}] train {int((split == 0).sum()):,}  val {int((split == 1).sum()):,}"
              f"  test {int((split == 2).sum()):,}", flush=True)
        t0 = time.time()
        prob, best = train_one(args.model, x, ei, y, split, args)
        prob_fold[f] = prob
        te = split == 2
        m = metrics_at(y[te], prob[te], 0.5)
        m.update({"fold": f, "n_test": int(te.sum()), "best_val_MCC": float(best)})
        per_fold.append(m)
        print(f"  fold {f} test: MCC {m['MCC']:.3f}  AUROC {m['AUROC']:.3f}  "
              f"unique R {m['unique_R']:.3f}  repeat R {m['repeat_R']:.3f}  ({time.time() - t0:.0f}s)")

    final = prob_fold.mean(axis=0)                     # nodes without a position
    has = fold >= 0
    final[has] = prob_fold[fold[has], np.where(has)[0]]   # held-out model of the node's own block

    pooled = {}
    if ok.sum():
        pooled = metrics_at(y[ok], final[ok], 0.5)
    mccs = [m["MCC"] for m in per_fold]
    print(f"\nPer-fold test MCC: {np.round(mccs, 3).tolist()}  mean {np.mean(mccs):.3f} +/- {np.std(mccs, ddof=1):.3f}")
    print(f"Pooled held-out MCC {pooled.get('MCC', float('nan')):.3f}  AUROC {pooled.get('AUROC', float('nan')):.3f}")

    tag = f"{graph}_cv_{args.features}" if args.model == "sage" else f"{graph}_cv_{args.model}_{args.features}"
    pd.DataFrame({"id": ids, "prob": final, "label": y, "fold": fold,
                  "label_src": labs["label_src"].values}).to_csv(
        os.path.join(args.out_dir, tag + "_preds.csv"), index=False)
    with open(os.path.join(args.out_dir, tag + "_summary.json"), "w") as fh:
        json.dump({"graph": graph, "model": args.model, "features": args.features, "seed": args.seed,
                   "per_fold": per_fold, "pooled_heldout": pooled}, fh, indent=2, default=float)
    print(f"Saved {tag}_preds.csv and {tag}_summary.json in {args.out_dir}/")


if __name__ == "__main__":
    main()
