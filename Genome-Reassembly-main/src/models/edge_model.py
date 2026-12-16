"""
edge_model.py -- learned join (edge) scorer. Predicts whether the join a -> b between two unitigs is correct.

Labels: links_*.csv from label_links.py (reference used for LABELS only: 1 correct, 0 wrong).
Features (all reference-free): k-mer coverage of a and b (log, ratio), lengths, fork sizes at both ends,
coverage rank/margin against the competing successors of a and predecessors of b, mutual-best flags, and the node
repeat probabilities from the block-CV predictions (preds CSV: id, prob).
Evaluation: 5-fold genomic-block CV (fold column of the links file). A labelled link is scored by the model that
never saw its block; unlabelled links get the mean of the 5 models. Scores are written only for links whose two
unitigs are both >= --min-len (the domain the labels cover); the walker leaves other joins to the rules.
Also prints an ablation (AUROC / average precision pooled over held-out folds) so we can see what the model adds.

Usage: python edge_model.py --unitigs reads21.unitigs.fa --links links_21x.csv \
         --preds cv_results/graph_21x_cv_all_preds.csv --out edge_scores_21x.csv
Optional (V4; defaults unchanged):
  --nested-probs DIR  for edge fold f, node probabilities (and the sibling features built from them) come from
                      DIR/nested_f{f}.csv (gbm_cv_preds.py --nested-out), i.e. from node models that never saw fold f
  --dedup-metrics     pooled AUROC/AP on one direction per link (the forward rows); scores are still written for both
  --no-es             HistGradientBoosting early_stopping=False (default 'auto' = random 10% split when > 10k rows)
  --metrics-out CSV   write the ablation table (pooled and per fold) as CSV
  Any of these also prints per-fold AUROC/AP.
Needs: numpy, pandas, scikit-learn
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repeat_aware_walker import flip, parse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--unitigs", required=True)
ap.add_argument("--links", required=True)
ap.add_argument("--preds", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--min-len", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--nested-probs", default="", help="DIR with nested_f{f}.csv from gbm_cv_preds.py --nested-out (V4)")
ap.add_argument("--dedup-metrics", action="store_true", help="metrics on one direction per link only (V4)")
ap.add_argument("--no-es", action="store_true", help="HistGradientBoosting early_stopping=False (V4)")
ap.add_argument("--metrics-out", default="", help="optional CSV of the ablation table (pooled + per fold)")
a = ap.parse_args()
v4 = bool(a.nested_probs or a.dedup_metrics or a.no_es or a.metrics_out)

seq, km, out = parse(a.unitigs)
ln = {n: len(s) for n, s in seq.items()}
prob = pd.read_csv(a.preds).set_index("id")["prob"].to_dict()
L = pd.read_csv(a.links)
L = L[(L.a.map(ln) >= a.min_len) & (L.b.map(ln) >= a.min_len)].reset_index(drop=True)
print(f"{len(L):,} links with both unitigs >= {a.min_len} bp; labelled: {(L.label >= 0).sum():,}")

# both directions of every link (the walker asks for the direction it walks), same label and fold
fwd = L[["a", "oa", "b", "ob", "label", "fold"]].copy()
rev = pd.DataFrame({"a": L.b, "oa": L.ob.map(flip), "b": L.a, "ob": L.oa.map(flip), "label": L.label, "fold": L.fold})
D = pd.concat([fwd, rev], ignore_index=True)


def feats(r):
    na, oa, nb, ob = r
    succ = [n for n, _ in out.get((na, oa), ())]
    pred = [n for n, _ in out.get((nb, flip(ob)), ())]
    sib_s = [n for n in succ if n != nb]
    sib_p = [n for n in pred if n != na]
    ka, kb = km[na], km[nb]
    best_s = max([km[n] for n in succ] or [kb])
    best_p = max([km[n] for n in pred] or [ka])
    ps = max([prob.get(n, 0.5) for n in sib_s] or [-1.0])
    pp = max([prob.get(n, 0.5) for n in sib_p] or [-1.0])
    return (np.log(ka + 1e-3), np.log(kb + 1e-3), np.log((kb + 1e-3) / (ka + 1e-3)), np.log(ln[na]), np.log(ln[nb]),
            len(succ), len(pred), kb / best_s, ka / best_p, float(kb >= best_s), float(ka >= best_p),
            prob.get(na, 0.5), prob.get(nb, 0.5), ps, pp, prob.get(nb, 0.5) - ps if ps >= 0 else 0.0)


names = ["log_ka", "log_kb", "log_ratio", "log_len_a", "log_len_b", "deg_out_a", "deg_in_b", "kb_vs_best_succ",
         "ka_vs_best_pred", "best_succ", "best_pred", "prob_a", "prob_b", "max_sib_prob_succ", "max_sib_prob_pred",
         "prob_b_minus_sib"]
X = np.array([feats(r) for r in zip(D.a, D.oa, D.b, D.ob)], dtype=np.float32)
print("features built:", X.shape)
P_COLS = [names.index(c) for c in ("prob_a", "prob_b", "max_sib_prob_succ", "max_sib_prob_pred", "prob_b_minus_sib")]


def prob_feats(r, pr):
    """the 5 probability columns of feats(), from the probability dict pr (same formulas)"""
    na, oa, nb, ob = r
    succ = [n for n, _ in out.get((na, oa), ())]
    pred = [n for n, _ in out.get((nb, flip(ob)), ())]
    ps = max([pr.get(n, 0.5) for n in succ if n != nb] or [-1.0])
    pp = max([pr.get(n, 0.5) for n in pred if n != na] or [-1.0])
    return (pr.get(na, 0.5), pr.get(nb, 0.5), ps, pp, pr.get(nb, 0.5) - ps if ps >= 0 else 0.0)


Xf = None
if a.nested_probs:      # one feature matrix per edge fold: node probabilities from models that never saw that fold
    Xf = []
    for f in range(5):
        pr = pd.read_csv(os.path.join(a.nested_probs, f"nested_f{f}.csv")).set_index("id")["prob"].to_dict()
        Xk = X.copy()
        Xk[:, P_COLS] = np.array([prob_feats(r, pr) for r in zip(D.a, D.oa, D.b, D.ob)], dtype=np.float32)
        Xf.append(Xk)
    print(f"nested node probabilities from {a.nested_probs}/nested_f{{0..4}}.csv")
sets = {"coverage ratio only": ["log_ratio"],
        "rule features (ratio, best-succ/pred, fork sizes)": ["log_ratio", "kb_vs_best_succ", "ka_vs_best_pred",
                                                               "best_succ", "best_pred", "deg_out_a", "deg_in_b"],
        "node repeat probabilities only": ["prob_a", "prob_b", "max_sib_prob_succ", "max_sib_prob_pred", "prob_b_minus_sib"],
        "all features": names}
lab = D.label.values
fold = D.fold.values
ok = lab >= 0
score_all = np.zeros(len(D), dtype=np.float32)
ev = ok.copy()                # rows the metrics are computed on
if a.dedup_metrics:
    ev[len(L):] = False       # rows 0..len(L)-1 are the forward direction, one per link
if v4:
    print(f"\n[V4] nested-probs: {a.nested_probs or 'no'} | dedup-metrics: {a.dedup_metrics} | early stopping: "
          f"{'off' if a.no_es else 'auto'} | metrics on {ev.sum():,} {'links (one direction)' if a.dedup_metrics else 'directed rows'}")
mrows = []
print(f"\nheld-out pooled over 5 genomic folds ({ok.sum():,} labelled directed links; wrong = positive class below)")
print(f"{'feature set':55s}  AUROC  AP(wrong)")
for sname, cols in sets.items():
    idx = [names.index(c) for c in cols]
    pw = np.zeros(len(D), dtype=np.float32)       # P(correct) held out
    pu = np.zeros(len(D), dtype=np.float32)
    nu = (~ok).sum()
    for f in range(5):
        tr = ok & (fold != f)
        kw = {"early_stopping": False} if a.no_es else {}
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=a.seed, **kw)
        Xu = X if Xf is None else Xf[f]      # nested: this fold's own feature matrix (train rows and test rows)
        m.fit(Xu[tr][:, idx], lab[tr])
        te = ok & (fold == f)
        pw[te] = m.predict_proba(Xu[te][:, idx])[:, 1]
        if nu:
            pu[~ok] += m.predict_proba(Xu[~ok][:, idx])[:, 1] / 5
    pw[~ok] = pu[~ok]
    auc = roc_auc_score(lab[ev], pw[ev])
    ap_wrong = average_precision_score(1 - lab[ev], 1 - pw[ev])
    print(f"{sname:55s}  {auc:.3f}  {ap_wrong:.3f}")
    if v4:
        mrows.append({"feature_set": sname, "fold": "pooled", "n": int(ev.sum()), "AUROC": auc, "AP_wrong": ap_wrong})
        pf = []
        for f in range(5):
            e = ev & (fold == f)
            two = len(np.unique(lab[e])) == 2
            fa = roc_auc_score(lab[e], pw[e]) if two else float("nan")
            fp = average_precision_score(1 - lab[e], 1 - pw[e]) if two else float("nan")
            pf.append((fa, fp))
            mrows.append({"feature_set": sname, "fold": f, "n": int(e.sum()), "AUROC": fa, "AP_wrong": fp})
        print(f"{'':55s}  per fold AUROC " + " ".join(f"{x[0]:.3f}" for x in pf) + " | AP " + " ".join(f"{x[1]:.3f}" for x in pf))
    if sname == "all features":
        score_all = pw
O = D[["a", "oa", "b", "ob"]].copy()
O["score"] = score_all
O.to_csv(a.out, index=False)
print(f"\nwrote {a.out} ({len(O):,} directed links)")
if a.metrics_out:
    pd.DataFrame(mrows).to_csv(a.metrics_out, index=False)
    print("wrote", a.metrics_out)
