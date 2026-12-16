"""label_sensitivity.py -- M7 / B6: how much do the node-level conclusions depend on the label definition? (node level only)

Compares alternative label sets for the SAME predictions, e.g. the RepeatMasker labels (graph_42x_cov70/nodes_labels.csv), the
end-multiplicity labels (end_multiplicity_labels.py -> graph_42x_endmult/) and the link labels (node_labels_from_links.py ->
graph_42x_linklabel/). Each --labels item is name=<graph dir or nodes_labels.csv> (columns id, label; label -1 = unlabelled).
Prints and writes:
  - per label set: labelled nodes, positive share, and the model's MCC / balanced accuracy / AUROC / confusion at --thr
    (no retraining: the predictions were trained on whatever label the model was trained on, usually RepeatMasker);
  - pairwise agreement matrix (nodes labelled in both: n, agreement, Cohen's kappa, and MCC of one label set vs the other).
--decision-ids restricts everything to decision-set nodes. Labels are never changed and nothing becomes a default (owner approval).
NOTE: this is a node-level view. Whether a label definition gives better ASSEMBLIES must be judged at matched N50 through
src/eval/frontier.py (walker runs per label set), not by these MCCs.
usage: python label_sensitivity.py --preds cv_results_42x70/graph_42x_cvs_base_preds.csv --labels rmsk=graph_42x_cov70 \
         endmult=graph_42x_endmult link=graph_42x_linklabel --out label_sensitivity_42x.csv
"""
import argparse, itertools, os
import numpy as np, pandas as pd
from sklearn.metrics import matthews_corrcoef, balanced_accuracy_score, roc_auc_score, confusion_matrix, cohen_kappa_score

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--preds", required=True, help="node predictions CSV (id, prob)")
ap.add_argument("--labels", nargs="+", required=True, help="name=<dir with nodes_labels.csv | csv> ...")
ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--decision-ids", default="")
ap.add_argument("--out", default="", help="CSV of the per-label-set metrics; <out>_agreement.csv gets the pairwise matrix")
a = ap.parse_args()
P = pd.read_csv(a.preds, usecols=lambda c: c in ("id", "prob")); P["id"] = P["id"].astype(str); P = P.drop_duplicates("id").set_index("id")
D = None
if a.decision_ids:
    try:
        t = pd.read_csv(a.decision_ids); D = set(t["id"].astype(str)) if "id" in t.columns else None
    except Exception: D = None
    if D is None: D = set(l.strip().split(",")[0] for l in open(a.decision_ids) if l.strip() and l.strip().lower() != "id")
labs = {}
for kv in a.labels:
    name, path = kv.split("=", 1)
    if os.path.isdir(path): path = os.path.join(path, "nodes_labels.csv")
    L = pd.read_csv(path, usecols=["id", "label"], low_memory=False); L["id"] = L["id"].astype(str)
    s = L.drop_duplicates("id").set_index("id").label.astype(int)
    if D is not None: s = s[s.index.isin(D)]
    labs[name] = s
rows = []
print(f"predictions {a.preds} ({len(P):,} nodes), threshold {a.thr}" + (f", decision set {len(D):,} ids" if D is not None else ""))
print(f"{'label set':<14} {'n':>9} {'pos share':>9} {'MCC':>7} {'bal.acc':>8} {'AUROC':>7}  confusion [[TN FP][FN TP]]")
for name, s in labs.items():
    s = s[s >= 0]; idx = s.index.intersection(P.index); y = s.loc[idx].values; p = P.loc[idx, "prob"].values; pr = (p >= a.thr).astype(int)
    two = len(np.unique(y)) == 2
    r = {"label_set": name, "n": len(idx), "pos_share": y.mean() if len(y) else np.nan,
         "MCC": matthews_corrcoef(y, pr) if len(y) else np.nan, "bal_acc": balanced_accuracy_score(y, pr) if two else np.nan,
         "AUROC": roc_auc_score(y, p) if two else np.nan, "confusion": str(confusion_matrix(y, pr, labels=[0, 1]).tolist()) if len(y) else ""}
    rows.append(r)
    print(f"{name:<14} {r['n']:>9,} {r['pos_share']:>9.3f} {r['MCC']:>7.3f} {r['bal_acc']:>8.3f} {r['AUROC']:>7.3f}  {r['confusion']}")
agr = []
print("\npairwise agreement (nodes labelled in both): n, agreement, Cohen's kappa, MCC")
for (n1, s1), (n2, s2) in itertools.combinations(labs.items(), 2):
    s1, s2 = s1[s1 >= 0], s2[s2 >= 0]; idx = s1.index.intersection(s2.index); u, v = s1.loc[idx].values, s2.loc[idx].values
    ok = len(idx) > 0 and len(np.unique(u)) == 2 and len(np.unique(v)) == 2
    r = {"a": n1, "b": n2, "n_both": len(idx), "agreement": float((u == v).mean()) if len(idx) else np.nan,
         "kappa": cohen_kappa_score(u, v) if ok else np.nan, "MCC": matthews_corrcoef(u, v) if ok else np.nan,
         "a1_b0": int(((u == 1) & (v == 0)).sum()), "a0_b1": int(((u == 0) & (v == 1)).sum())}
    agr.append(r)
    print(f"  {n1} vs {n2}: n {r['n_both']:,}  agreement {r['agreement']:.3f}  kappa {r['kappa']:.3f}  MCC {r['MCC']:.3f}  "
          f"({n1}=1,{n2}=0: {r['a1_b0']:,}; {n1}=0,{n2}=1: {r['a0_b1']:,})")
names = list(labs); M = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
for r in agr: M.loc[r["a"], r["b"]] = M.loc[r["b"], r["a"]] = r["agreement"]
print("\nagreement matrix:\n" + M.round(3).to_string())
print("\nnote: node-level only. Compare label definitions for ASSEMBLY quality at matched N50 with src/eval/frontier.py "
      "(walker runs per label set); no label definition becomes a default without the owner's approval.")
if a.out:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False, float_format="%.4f")
    base = os.path.splitext(a.out)[0]; pd.DataFrame(agr).to_csv(base + "_agreement.csv", index=False, float_format="%.4f")
    print(f"wrote {a.out} and {base}_agreement.csv")
