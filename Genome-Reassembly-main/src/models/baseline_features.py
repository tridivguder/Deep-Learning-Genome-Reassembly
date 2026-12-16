"""
baseline_features.py

Features-only baseline for unique-vs-repeat on a graph folder produced by
build_graph_and_labels.py. No graph structure is used beyond the per-node link
counts, so this is the number the GNN has to beat.

Usage
  python baseline_features.py --graph-dir graph_7x
  python baseline_features.py --graph-dir graph_7x --only-rmsk

Needs: pandas, scikit-learn  (conda install pandas scikit-learn)
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (matthews_corrcoef, precision_recall_fscore_support,
                             roc_auc_score)

FEATURE_SETS = {
    "coverage_only": ["cov_log"],
    "no_graph": ["len_log", "kc_log", "cov_log", "gc"],
    "all_features": ["len_log", "kc_log", "cov_log", "gc",
                     "deg_left", "deg_right", "deg_total"],
}


def evaluate(name, clf, part, cols):
    if len(part) == 0 or part.label.nunique() < 2:
        print(f"  {name}: not enough data")
        return
    prob = clf.predict_proba(part[cols])[:, 1]
    pred = (prob >= 0.5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(
        part.label, pred, labels=[0, 1], zero_division=0)
    mcc = matthews_corrcoef(part.label, pred)
    auc = roc_auc_score(part.label, prob)
    print(f"  {name:5s} unique P/R/F1 {p[0]:.3f}/{r[0]:.3f}/{f[0]:.3f} | "
          f"repeat P/R/F1 {p[1]:.3f}/{r[1]:.3f}/{f[1]:.3f} | "
          f"MCC {mcc:.3f} | AUROC {auc:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-dir", required=True)
    ap.add_argument("--only-rmsk", action="store_true",
                    help="drop multi_hit repeats; keep rmsk repeats and clean uniques")
    ap.add_argument("--max-train", type=int, default=200_000)
    args = ap.parse_args()

    feats = pd.read_csv(os.path.join(args.graph_dir, "nodes_features.csv"))
    labs = pd.read_csv(os.path.join(args.graph_dir, "nodes_labels.csv"))
    df = feats.merge(labs[["id", "label", "label_src", "split"]], on="id")
    df = df[df.label.isin([0, 1]) & df.split.isin([0, 1, 2])]
    if args.only_rmsk:
        df = df[df.label_src.isin(["rmsk", "single_hit_clean"])]

    names = {0: "train", 1: "val", 2: "test"}
    print("Class balance (fraction repeat) per split:")
    for s in (0, 1, 2):
        part = df[df.split == s]
        frac = part.label.mean() if len(part) else float("nan")
        print(f"  {names[s]:5s} n={len(part):>7,}  repeat={frac:.3f}")

    train = df[df.split == 0]
    if len(train) > args.max_train:
        train = train.sample(args.max_train, random_state=0)
    val, test = df[df.split == 1], df[df.split == 2]

    for set_name, cols in FEATURE_SETS.items():
        print(f"\n[{set_name}] features: {cols}")
        clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                     n_jobs=-1, class_weight="balanced",
                                     random_state=0)
        clf.fit(train[cols], train.label)
        evaluate("val", clf, val, cols)
        evaluate("test", clf, test, cols)
        if set_name == "all_features":
            imp = sorted(zip(cols, clf.feature_importances_), key=lambda x: -x[1])
            print("  importances:", ", ".join(f"{c}={v:.3f}" for c, v in imp))


if __name__ == "__main__":
    main()
