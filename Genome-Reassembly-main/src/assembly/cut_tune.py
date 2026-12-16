"""cut_tune.py -- M6b: nested grouped CV of the breakpoint classifier's hyperparameters (AP objective; QUAST is never used).

Reads candidates_scored.csv (cut_ml.py; candidates, labels and the 5 genomic-block groups are taken as they are: cand-max and tol define
the labels and are NOT tuned). Outer loop: each of the 5 groups is held out once. Inner loop: leave-one-group-out CV over the 4 training
groups only; every grid point (learning rate x max_iter x positive-class-weight cap [x feature variant]) is scored by the pooled inner AP,
the best one is refitted on the 4 training groups and scores the outer group. The same outer folds are scored with the default
(lr 0.08, max_iter 300, cap 20, the base features) for comparison. Reported: outer pooled AP / AUROC of tuned vs default, per-fold
choices, and the most frequently chosen setting (the one to pass to cut_ml.py --hgb-lr/--hgb-iter/--cw-cap).

flank / kk: they change the repeat-likeness FEATURES, so they can only be tuned if those features were computed for the alternatives.
Run cut_ml.py with the same contigs/windows/PAF and --flank F --kk K --no-fasta into another directory (candidates and labels are then
identical) and pass --alt-cand f40k21=<dir>/candidates_scored.csv ...; its L_*/R_*/rep_* columns replace the base ones in that variant.
Without --alt-cand, flank and kk are not tuned (stated in the output).
Note: HistGradientBoosting uses early stopping on >10,000 rows (sklearn 'auto'), so max_iter is an upper bound, as in cut_ml.py.
usage: python cut_tune.py --cand assembly_break_ml2/candidates_scored.csv [--extra-feats flank_nprob_42x.csv] [--alt-cand name=csv ...]
                          --out cut_tune_42x.csv
"""
import argparse, itertools, json, os, sys, time
from collections import Counter
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--cand", required=True)
ap.add_argument("--extra-feats", default="", help="CSV keyed (contig, pos) of extra features (as cut_ml.py --extra-feats)")
ap.add_argument("--drop-feats", default="", help="comma list of features to remove (as cut_ml.py --drop-feats)")
ap.add_argument("--alt-cand", nargs="*", default=[], help="name=candidates_scored.csv of a cut_ml.py run with another --flank/--kk")
ap.add_argument("--lr", default="0.03,0.08,0.15"); ap.add_argument("--iters", default="150,300,600"); ap.add_argument("--caps", default="5,20,50")
ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "0")))
ap.add_argument("--out", default="", help="CSV of per-outer-fold results; a .json summary is written next to it")
a = ap.parse_args()
t0 = time.time()

C = pd.read_csv(a.cand)
REPCOL = lambda cols: [c for c in cols if c.startswith(("L_", "R_", "rep_"))]
if a.extra_feats:
    E = pd.read_csv(a.extra_feats); E = E.drop(columns=[c for c in ("contig_name",) if c in E.columns])
    clash = [c for c in E.columns if c not in ("contig", "pos") and c in C.columns]
    if clash: raise SystemExit(f"--extra-feats columns already in --cand: {clash}")
    C = C.merge(E, on=["contig", "pos"], how="left", validate="m:1")
NONF = {"contig", "pos", "group", "label", "prob", "contig_name"}
FEAT = [c for c in C.columns if c not in NONF and not c.startswith("xfer_")]
if a.drop_feats:
    drop = [x.strip() for x in a.drop_feats.split(",") if x.strip()]
    unk = [x for x in drop if x not in FEAT]
    if unk: raise SystemExit(f"--drop-feats: unknown {unk}")
    FEAT = [c for c in FEAT if c not in drop]
variants = {"base": C[FEAT].astype(np.float32).values}
for kv in a.alt_cand:
    name, path = kv.split("=", 1); A = pd.read_csv(path)
    if len(A) != len(C) or not (A.contig.values == C.contig.values).all() or not (A.pos.values == C.pos.values).all() \
            or not (A.label.values == C.label.values).all():
        raise SystemExit(f"--alt-cand {name}: candidates/labels differ from --cand (same contigs, windows, PAF, cand-max, tol needed)")
    cols = [c for c in FEAT if c not in REPCOL(FEAT)] + REPCOL(A.columns)
    D = pd.concat([C[[c for c in FEAT if c not in REPCOL(FEAT)]], A[REPCOL(A.columns)]], axis=1)
    variants[name] = D[cols].astype(np.float32).values
ok = C.label.values >= 0
y = C.label.values[ok]; g = C.group.values[ok]; variants = {k: v[ok] for k, v in variants.items()}
print(f"{ok.sum():,} labelled candidates, {int(y.sum()):,} positives ({y.mean() * 100:.1f}%); {len(FEAT)} base features; "
      f"feature variants: {list(variants)}" + ("" if a.alt_cand else "  (flank/kk NOT tuned: no --alt-cand feature columns given)"), flush=True)

def fit_pred(X, tr, te, lr, it, cap):
    w = np.where(y[tr] == 1, min(cap, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)), 1.0)
    m = HistGradientBoostingClassifier(max_iter=it, learning_rate=lr, random_state=a.seed).fit(X[tr], y[tr], sample_weight=w)
    return m.predict_proba(X[te])[:, 1]

grid = list(itertools.product(list(variants), [float(x) for x in a.lr.split(",")], [int(x) for x in a.iters.split(",")],
                              [float(x) for x in a.caps.split(",")]))
DEFAULT = ("base", 0.08, 300, 20.0)
print(f"grid: {len(grid)} settings x 4 inner folds x 5 outer folds = {len(grid) * 20:,} fits (+ defaults)", flush=True)
p_tuned = np.zeros(len(y)); p_def = np.zeros(len(y)); rows = []
for f in sorted(np.unique(g)):
    otr, ote = np.where(g != f)[0], np.where(g == f)[0]
    best, best_ap, inner = None, -1.0, []
    for s in grid:
        v, lr, it, cap = s; pin = np.zeros(len(otr))
        for h in sorted(np.unique(g[otr])):
            itr, ite = otr[g[otr] != h], np.where(g[otr] == h)[0]
            pin[ite] = fit_pred(variants[v], itr, otr[ite], lr, it, cap)
        apv = average_precision_score(y[otr], pin); inner.append((s, apv))
        if apv > best_ap: best, best_ap = s, apv
    def_inner = dict(inner).get(DEFAULT, np.nan)
    p_tuned[ote] = fit_pred(variants[best[0]], otr, ote, *best[1:])
    p_def[ote] = fit_pred(variants["base"], otr, ote, *DEFAULT[1:])
    r = {"outer_fold": int(f), "n_test": len(ote), "n_pos_test": int(y[ote].sum()), "variant": best[0], "lr": best[1], "max_iter": best[2],
         "cw_cap": best[3], "inner_AP_best": best_ap, "inner_AP_default": def_inner,
         "outer_AP_tuned": average_precision_score(y[ote], p_tuned[ote]), "outer_AP_default": average_precision_score(y[ote], p_def[ote]),
         "outer_AUROC_tuned": roc_auc_score(y[ote], p_tuned[ote]), "outer_AUROC_default": roc_auc_score(y[ote], p_def[ote])}
    rows.append(r)
    print(f"outer fold {f}: chose {best} (inner AP {best_ap:.3f}, default {def_inner:.3f}); outer AP tuned {r['outer_AP_tuned']:.3f} vs "
          f"default {r['outer_AP_default']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
summ = {"cand": a.cand, "extra_feats": a.extra_feats, "drop_feats": a.drop_feats, "variants": list(variants), "seed": a.seed,
        "flank_kk_tuned": bool(a.alt_cand),
        "pooled_outer_AP_tuned": average_precision_score(y, p_tuned), "pooled_outer_AP_default": average_precision_score(y, p_def),
        "pooled_outer_AUROC_tuned": roc_auc_score(y, p_tuned), "pooled_outer_AUROC_default": roc_auc_score(y, p_def),
        "mean_fold_AP_tuned": float(np.mean([r["outer_AP_tuned"] for r in rows])),
        "mean_fold_AP_default": float(np.mean([r["outer_AP_default"] for r in rows]))}
mode = Counter((r["variant"], r["lr"], r["max_iter"], r["cw_cap"]) for r in rows).most_common(1)[0]
summ["most_chosen"] = {"variant": mode[0][0], "lr": mode[0][1], "max_iter": mode[0][2], "cw_cap": mode[0][3], "n_folds": mode[1]}
print(f"\npooled outer (nested, never QUAST): AP tuned {summ['pooled_outer_AP_tuned']:.4f} vs default {summ['pooled_outer_AP_default']:.4f};  "
      f"AUROC tuned {summ['pooled_outer_AUROC_tuned']:.4f} vs default {summ['pooled_outer_AUROC_default']:.4f}")
print(f"most chosen setting: {summ['most_chosen']}  -> cut_ml.py --hgb-lr {mode[0][1]} --hgb-iter {mode[0][2]} --cw-cap {mode[0][3]:g}"
      + ("" if mode[0][0] == "base" else f" with the features of variant {mode[0][0]}"))
print("note: the outer AP of 'tuned' is the honest estimate of the tuning procedure; the most-chosen setting refitted on all data has no "
      "untouched test set left (report the nested number).")
if a.out:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False, float_format="%.4f")
    json.dump(summ, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(f"wrote {a.out} and {os.path.splitext(a.out)[0]}.json")
