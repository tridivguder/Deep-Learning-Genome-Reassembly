"""
split_sensitivity.py -- V7: how optimistic are the repeat-class metrics because multi-copy nodes have copies in other folds?
EVALUATION ONLY: labels and folds are read as they are; nothing is relabelled and no split changes.

build_graph_and_labels.py puts a labelled unitig in the fold of ref_pos = start of its best deduplicated alignment
(hits sorted by identity, ties in PAF order) with the rule fold = (pos // block_size) % 5. A multi-hit (repeat) unitig can
have other copies in blocks of other folds, so similar sequence sits on both sides of a train/test split.
This script re-reads the same unitig-vs-reference PAF with the same filter (query length >= --min-label-len, query
coverage >= --min-cov, identity >= --min-id, then the same overlap dedupe) and puts every evaluated node in one class:
  single        exactly one retained hit
  multi_same    >= 2 hits, all in the fold of the assigned block   (fold = (hit start // block_size) % folds)
  multi_cross   >= 2 hits spanning several folds
and reports, per prediction file, metrics on
  (a) all      every evaluated node (label 0/1, fold >= 0)
  (b) clean    single + multi_same (no copy outside the node's own fold)
  (c) cross    multi_cross only
plus single and multi_same separately. Note: every multi-hit node is labelled repeat (label rule n_hits >= 2), so subset (c)
has no unique nodes: MCC/AUROC/AP inside it are undefined. For it, and for every subset, the script also reports
recall@thr and AUROC/AP of the subset's repeats against ALL evaluated unique nodes ("vs_all_unique").
Reading the table: (b) clean vs (a) all also changes the repeat mix (multi-hit repeats are the easy ones), so the cleanest
leakage contrast is cross vs multi_same (both multi-hit repeats; only whether a copy sits in another fold differs).
"Same fold" means the fold GROUP (block index % folds), since that decides train/test; two different physical blocks of the
same group are both in the test fold.

Use the same --min-cov / --min-id / --block-size as the graph was built with (graph_42x_cov70: --min-cov 0.7).
The script checks that the recomputed hit count and first-hit position agree with nodes_labels.csv and prints mismatches.

Usage: python split_sensitivity.py --graph-dir graph_42x_cov70 --paf work42/unitigs42_vs_ref.paf --min-cov 0.7 \
         --preds cv_results_42x70/graph_42x_cvs_base_preds.csv cv_gbm/gbm_nohomology_preds.csv --out split_sens_42x.csv
Needs: numpy, pandas, scikit-learn
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.join(_here, "..", "graph")]
from build_graph_and_labels import dedupe, read_paf  # noqa: E402  (same PAF filter and dedupe as the labels)

ap = argparse.ArgumentParser()
ap.add_argument("--graph-dir", required=True, help="dir with nodes_labels.csv")
ap.add_argument("--paf", required=True, help="unitigs-vs-reference PAF used by build_graph_and_labels.py")
ap.add_argument("--preds", nargs="+", required=True, help="prediction CSVs: id, prob, label, fold")
ap.add_argument("--names", nargs="*", default=None, help="optional short names, one per --preds file")
ap.add_argument("--min-label-len", type=int, default=64)
ap.add_argument("--min-cov", type=float, default=0.9)
ap.add_argument("--min-id", type=float, default=0.9)
ap.add_argument("--block-size", type=int, default=5_000_000)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--out", required=True, help="output CSV")
a = ap.parse_args()
if a.names and len(a.names) != len(a.preds):
    raise SystemExit("--names needs one name per --preds file")

Lb = pd.read_csv(os.path.join(a.graph_dir, "nodes_labels.csv"), low_memory=False)[["id", "label", "n_hits", "ref_pos"]]
hits, _ = read_paf(a.paf, a.min_label_len, a.min_cov, a.min_id)
cls, nh, p0 = {}, {}, {}
for q, hs in hits.items():
    hs = dedupe(hs)
    if not hs:
        continue
    g0 = (hs[0][0] // a.block_size) % a.folds
    gs = {(s // a.block_size) % a.folds for s, _, _ in hs}
    cls[q] = "single" if len(hs) == 1 else ("multi_same" if gs == {g0} else "multi_cross")
    nh[q], p0[q] = len(hs), hs[0][0]
Lb["cls"] = Lb.id.map(cls)
Lb["n_hits_re"] = Lb.id.map(nh)
Lb["pos_re"] = Lb.id.map(p0)
lab01 = Lb.label.isin([0, 1])
bad_n = int((lab01 & (Lb.n_hits_re.fillna(0).astype(int) != Lb.n_hits)).sum())
bad_p = int((lab01 & (Lb.pos_re.fillna(-1).astype(np.int64) != Lb.ref_pos)).sum())
print(f"{lab01.sum():,} labelled 0/1 nodes; recomputed hits disagree with nodes_labels.csv: n_hits {bad_n:,}, ref_pos {bad_p:,}"
      + ("  <-- check --min-cov/--min-id/--paf match the graph build" if bad_n or bad_p else ""))
print("class counts (labelled 0/1):", Lb[lab01].cls.value_counts(dropna=False).to_dict())


def metrics(y, p, yneg_p):
    """y/p: subset labels/probs; yneg_p: probs of all evaluated unique nodes"""
    r = {"n": int(len(y)), "n_repeat": int((y == 1).sum()), "n_unique": int((y == 0).sum())}
    pr = (p >= a.thr).astype(int)
    two = len(np.unique(y)) == 2
    r["MCC"] = matthews_corrcoef(y, pr) if two else np.nan
    r["AUROC"] = roc_auc_score(y, p) if two else np.nan
    r["AP_repeat"] = average_precision_score(y, p) if two else np.nan
    r["recall_repeat"] = float(pr[y == 1].mean()) if (y == 1).any() else np.nan
    r["specificity"] = float(1 - pr[y == 0].mean()) if (y == 0).any() else np.nan
    pos = p[y == 1]
    if len(pos) and len(yneg_p):
        yy = np.r_[np.ones(len(pos)), np.zeros(len(yneg_p))]
        pp = np.r_[pos, yneg_p]
        r["AUROC_vs_all_unique"] = roc_auc_score(yy, pp)
        r["AP_vs_all_unique"] = average_precision_score(yy, pp)
    else:
        r["AUROC_vs_all_unique"] = r["AP_vs_all_unique"] = np.nan
    return r


rows = []
for k, path in enumerate(a.preds):
    name = a.names[k] if a.names else os.path.basename(path).replace("_preds.csv", "")
    P = pd.read_csv(path, low_memory=False)
    M = P[["id", "prob", "label", "fold"]].merge(Lb[["id", "label", "ref_pos", "cls"]], on="id", how="left", suffixes=("", "_lab"))
    ev = M.label.isin([0, 1]) & (M.fold >= 0) & M.prob.notna()
    E = M[ev]
    lab_diff = int((E.label != E.label_lab).sum())
    fold_re = np.where(E.ref_pos >= 0, (E.ref_pos // a.block_size) % a.folds, -1)
    fold_diff = int((fold_re != E.fold.values).sum())
    no_cls = int(E.cls.isna().sum())
    if lab_diff or fold_diff or no_cls:
        print(f"[{name}] WARNING: label differs from nodes_labels.csv for {lab_diff:,}, fold differs from the block rule for "
              f"{fold_diff:,}, no recomputed hit for {no_cls:,} evaluated nodes (those are left out of the clean/cross views)")
    y, p, c = E.label.values.astype(int), E.prob.values.astype(float), E.cls.values
    neg = p[y == 0]
    views = {"all": np.ones(len(E), bool), "clean": np.isin(c, ["single", "multi_same"]), "cross": c == "multi_cross",
             "single": c == "single", "multi_same": c == "multi_same"}
    for v, s in views.items():
        r = {"preds": name, "view": v}
        r.update(metrics(y[s], p[s], neg))
        rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(a.out, index=False, float_format="%.4f")
pd.set_option("display.width", 200)
print(R.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("Note: clean drops the multi-hit repeats crossing folds, which are also the easiest repeats, so clean - all mixes leakage with\n"
      "a change of repeat mix. The like-for-like leakage contrast is cross vs multi_same (both multi-hit repeats).")
for name, G in R.groupby("preds", sort=False):
    g = G.set_index("view")
    d = g.loc["clean", "MCC"] - g.loc["all", "MCC"]
    dx = g.loc["cross", "AUROC_vs_all_unique"] - g.loc["multi_same", "AUROC_vs_all_unique"]
    print(f"[{name}] MCC clean - all = {d:+.3f}  AUROC clean - all = {g.loc['clean', 'AUROC'] - g.loc['all', 'AUROC']:+.3f}"
          + ("  (gap > 0.03 MCC)" if abs(d) > 0.03 else "")
          + f" | cross vs multi_same: recall {g.loc['cross', 'recall_repeat']:.3f} vs {g.loc['multi_same', 'recall_repeat']:.3f}, "
          f"AUROC vs all unique {dx:+.3f}")
print("wrote", a.out)
