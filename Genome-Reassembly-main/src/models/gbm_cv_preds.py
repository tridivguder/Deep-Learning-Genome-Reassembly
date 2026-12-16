"""gbm_cv_preds.py -- 5-fold genomic-block CV of gradient boosting on label-free node features, same folds as block_cv_stacked.py
(test = block group f, val group (f-1)%5 left out, train = the other 3 groups), held-out predictions for EVERY node.
Feature sets: BASE (7 node features) + neighbour/flow aggregates ("rich"), optionally + homology features (--extra).
Output: <out-dir>/<tag>_preds.csv (id, prob, label, fold, label_src), _summary.json.
usage: python gbm_cv_preds.py --graph-dir graph_42x_cov70 --extra homology_42x.csv --tag gbm_homology --out-dir cv_gbm
--nested-out DIR (optional, V4): nested probabilities for second-order stacking (edge_model.py --nested-probs DIR). For outer fold f
and inner test group g != f the inner model trains on the 3 groups not in {f, g} (same training size as the outer models, which train
on the 3 groups not in {f, (f-1)%5}); M_{f,g} = M_{g,f}, so 10 extra fits. Ungrouped nodes get the mean of the 4 inner models.
The default outputs (_preds.csv, _summary.json) are unchanged."""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (matthews_corrcoef, roc_auc_score, accuracy_score, balanced_accuracy_score, f1_score)
def _common(mod):   # E7: src/common/<mod>.py of this repo, found via realpath (works through the ~/work symlinks); None -> local copy
    import importlib, os as _o, sys as _s
    if _o.environ.get("DL_NO_COMMON"): return None   # DL_NO_COMMON=1 forces the local copy (used by the identical-output checks)
    src = _o.path.dirname(_o.path.dirname(_o.path.realpath(__file__)))
    _s.path.insert(0, src)
    try:
        m = importlib.import_module("common." + mod)
        ok = _o.path.normcase(_o.path.dirname(_o.path.realpath(m.__file__))) == _o.path.normcase(_o.path.join(src, "common"))
        return m if ok else None
    except Exception:
        return None
    finally:
        if src in _s.path: _s.path.remove(src)

ap = argparse.ArgumentParser(); ap.add_argument("--graph-dir", required=True); ap.add_argument("--extra", default="")
ap.add_argument("--tag", default="gbm"); ap.add_argument("--out-dir", default="cv_gbm"); ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--block-size", type=int, default=5_000_000); ap.add_argument("--iters", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--nested-out", default="", help="V4: also write DIR/nested_f{f}.csv (id, prob): for outer fold f, every node NOT in f "
                "gets its prob from an inner block-CV model that never saw fold f's labels; nodes in f keep the normal outer prob")
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
F = pd.read_csv(os.path.join(a.graph_dir, "nodes_features.csv"))
L = pd.read_csv(os.path.join(a.graph_dir, "nodes_labels.csv"), low_memory=False).set_index("id").loc[F["id"].values].reset_index()
E = pd.read_csv(os.path.join(a.graph_dir, "edges.csv"))
idx = pd.Series(np.arange(len(F)), index=F["id"].values)
BASE = ["len_log", "kc_log", "cov_log", "gc", "deg_left", "deg_right", "deg_total"]
u, v = idx.loc[E.u.values].values, idx.loc[E.v.values].values
src, dst = np.concatenate([u, v]), np.concatenate([v, u])
X = F[BASE].copy()
for col in ("cov_log", "len_log", "deg_total"):
    g = pd.DataFrame({"s": src, "x": F[col].values[dst]}).groupby("s").x.agg(["mean", "max", "min"])
    for k in ("mean", "max", "min"): X[f"nb_{col}_{k}"] = g[k].reindex(np.arange(len(F))).values
X["n_nb"] = np.bincount(src, minlength=len(F))
cov = np.expm1(F.cov_log.values)
nbsum = pd.Series(cov[dst]).groupby(src).sum().reindex(np.arange(len(F))).values
X["flow_ratio"] = np.log1p(cov) - np.log1p(np.nan_to_num(nbsum)); X["cov_minus_nbmean"] = F.cov_log.values - X["nb_cov_log_mean"].values
if a.extra:
    H = pd.read_csv(a.extra).set_index("id").reindex(F["id"].values).fillna(0.0)
    for k in H.columns: X[k] = H[k].values
X = X.fillna(0.0).astype(np.float32)
print(f"{len(F):,} nodes, {X.shape[1]} features ({'with' if a.extra else 'without'} homology)")

y = L.label.values; pos = L.ref_pos.values.astype(np.int64)
_bl = _common("blocks")
group = (_bl.cv_fold(pos, a.block_size, a.folds) if _bl is not None
         else np.where(pos >= 0, (pos // a.block_size) % a.folds, -1))
ok = ((y == 0) | (y == 1)) & (group >= 0)
prob_fold = np.zeros((a.folds, len(F)), np.float32); per_fold = []
for f in range(a.folds):
    v = (f - 1) % a.folds; T = [g for g in range(a.folds) if g not in (f, v)]
    tr = np.where(ok & np.isin(group, T))[0]; te = np.where(ok & (group == f))[0]
    w = np.where(y[tr] == 1, 0.5 / y[tr].mean(), 0.5 / (1 - y[tr].mean()))
    m = HistGradientBoostingClassifier(max_iter=a.iters, random_state=a.seed).fit(X.iloc[tr], y[tr], sample_weight=w)
    prob_fold[f] = m.predict_proba(X)[:, 1]
    p = prob_fold[f][te]; pr = (p >= 0.5).astype(int)
    r = {"fold": f, "n_test": int(len(te)), "accuracy": accuracy_score(y[te], pr), "balanced_acc": balanced_accuracy_score(y[te], pr),
         "F1_repeat": f1_score(y[te], pr), "MCC": matthews_corrcoef(y[te], pr), "AUROC": roc_auc_score(y[te], p)}
    per_fold.append(r); print(f"fold {f}: acc {r['accuracy']:.3f}  bal.acc {r['balanced_acc']:.3f}  MCC {r['MCC']:.3f}  AUROC {r['AUROC']:.3f}", flush=True)
if _bl is not None:
    final = _bl.heldout_prob(prob_fold, group)
else:   # local copy (same output)
    final = prob_fold.mean(0); has = group >= 0
    final[has] = prob_fold[group[has], np.where(has)[0]]
pr = (final[ok] >= 0.5).astype(int)
pooled = {"accuracy": accuracy_score(y[ok], pr), "balanced_acc": balanced_accuracy_score(y[ok], pr), "F1_repeat": f1_score(y[ok], pr),
          "MCC": matthews_corrcoef(y[ok], pr), "AUROC": roc_auc_score(y[ok], final[ok]), "majority_acc": float(max(y[ok].mean(), 1 - y[ok].mean()))}
mc = [r["MCC"] for r in per_fold]
print(f"\nper-fold MCC {np.round(mc, 3).tolist()}  mean {np.mean(mc):.3f} +/- {np.std(mc, ddof=1):.3f}")
print("pooled held-out: " + "  ".join(f"{k} {v:.4f}" for k, v in pooled.items()))
pd.DataFrame({"id": F["id"].values, "prob": final, "label": y, "fold": group, "label_src": L.label_src.values}).to_csv(
    os.path.join(a.out_dir, f"{a.tag}_preds.csv"), index=False)
json.dump({"tag": a.tag, "per_fold": per_fold, "pooled_heldout": pooled}, open(os.path.join(a.out_dir, f"{a.tag}_summary.json"), "w"), indent=2)
print("saved", os.path.join(a.out_dir, f"{a.tag}_preds.csv"))

if a.nested_out:
    # V4: nested block CV. Inner model for the unordered pair {f, g} trains on labelled nodes of the other groups only,
    # so it never sees fold f's (or g's) labels; it scores group-g nodes in nested_f and group-f nodes in nested_g.
    os.makedirs(a.nested_out, exist_ok=True)
    inner = {}
    for f in range(a.folds):
        for g in range(f + 1, a.folds):
            T = [h for h in range(a.folds) if h not in (f, g)]
            tr = np.where(ok & np.isin(group, T))[0]
            w = np.where(y[tr] == 1, 0.5 / y[tr].mean(), 0.5 / (1 - y[tr].mean()))
            m = HistGradientBoostingClassifier(max_iter=a.iters, random_state=a.seed).fit(X.iloc[tr], y[tr], sample_weight=w)
            inner[(f, g)] = inner[(g, f)] = m.predict_proba(X)[:, 1].astype(np.float32)
            print(f"nested: inner model without groups {{{f},{g}}} fitted ({len(tr):,} train nodes)", flush=True)
    for f in range(a.folds):
        others = [g for g in range(a.folds) if g != f]
        p = np.mean([inner[(f, g)] for g in others], axis=0).astype(np.float32)   # ungrouped nodes
        for g in others:
            sel = group == g; p[sel] = inner[(f, g)][sel]
        sel = group == f; p[sel] = prob_fold[f][sel]                                # fold f itself: the normal outer prob
        rest = ok & (group != f)
        auc = roc_auc_score(y[rest], p[rest]) if len(np.unique(y[rest])) == 2 else float("nan")
        mcc = matthews_corrcoef(y[rest], (p[rest] >= 0.5).astype(int))
        print(f"nested_f{f}: nodes outside fold {f} scored without fold {f}: MCC {mcc:.3f}  AUROC {auc:.3f}", flush=True)
        pd.DataFrame({"id": F["id"].values, "prob": p}).to_csv(os.path.join(a.nested_out, f"nested_f{f}.csv"), index=False)
    print("saved nested probabilities in", a.nested_out)
