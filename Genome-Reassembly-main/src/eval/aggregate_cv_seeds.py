"""aggregate_cv_seeds.py -- the A3 table: multi-seed genomic-block CV of the node classifiers.

Reads the per-seed prediction files written by `cv_fast.py --seeds ...`:
    <graph>_cv_<features>_seed<N>_preds.csv          (GraphSAGE)
    <graph>_cv_<model>_<features>_seed<N>_preds.csv  (mlp / gcn / gat)
(columns id, prob, label, fold, label_src). For every seed it computes, on the labelled nodes with a block (label in
{0,1} and fold >= 0; every such node's prob comes from the fold model that never saw its block):
    pooled MCC, balanced accuracy (both at prob >= --thr, default 0.5), AUROC, AUPRC (average precision, repeat = 1),
    and the fold-wise test MCC (mean and sd over the folds of that seed).
It then reports mean +/- sd over the seeds (sd with ddof=1) per (graph, model, features).

Outputs (prefix --out, default cv_results/cv_seeds_A3):
    <out>.csv            one row per (graph, model, features): n_seeds, seeds, <metric>_mean / <metric>_sd,
                         foldMCC_mean / foldMCC_sd (over seeds of the per-seed fold mean),
                         foldMCC_within_sd (mean over seeds of the per-seed fold sd), fold<f>_MCC_mean / _sd
    <out>_per_seed.csv   one row per (graph, model, features, seed)
    <out>.md             the markdown table (mean +/- sd)

usage: python aggregate_cv_seeds.py --cv-dir cv_results [--graphs graph_21x graph_42x_cov70] [--out cv_results/cv_seeds_A3]
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, matthews_corrcoef,
                             roc_auc_score)

PAT = re.compile(r"^(?P<graph>.+?)_cv_(?:(?P<model>mlp|gcn|gat|sage)_)?(?P<feat>all|base)_seed(?P<seed>\d+)_preds\.csv$")
MODEL_ORDER = {"mlp": 0, "gcn": 1, "sage": 2, "gat": 3}
METRICS = ["MCC", "AUROC", "AUPRC", "BalAcc"]


def per_seed_metrics(path, thr):
    d = pd.read_csv(path, usecols=["prob", "label", "fold"])
    d = d[d.label.isin([0, 1]) & (d.fold >= 0)]
    y, p, fold = d.label.values.astype(int), d.prob.values.astype(float), d.fold.values.astype(int)
    pred = (p >= thr).astype(int)
    out = {"n_nodes": len(y), "repeat_share": float(y.mean()),
           "MCC": matthews_corrcoef(y, pred), "AUROC": roc_auc_score(y, p),
           "AUPRC": average_precision_score(y, p), "BalAcc": balanced_accuracy_score(y, pred)}
    fm = {}
    for f in sorted(np.unique(fold)):
        m = fold == f
        fm[int(f)] = matthews_corrcoef(y[m], pred[m])
    for f, v in fm.items():
        out[f"fold{f}_MCC"] = v
    vals = np.array(list(fm.values()))
    out["foldMCC_mean"] = float(vals.mean())
    out["foldMCC_sd_within"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
    return out


def sd(v):
    v = np.asarray(v, dtype=float)
    return float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv-dir", default="cv_results", help="folder with the *_seed<N>_preds.csv files")
    ap.add_argument("--graphs", nargs="*", default=None, help="only these graph names (default: all found)")
    ap.add_argument("--models", nargs="*", default=None, help="only these models (default: all found)")
    ap.add_argument("--features", nargs="*", default=None, help="only these feature sets (default: all found)")
    ap.add_argument("--thr", type=float, default=0.5, help="threshold for MCC / balanced accuracy (default 0.5)")
    ap.add_argument("--out", default=None, help="output prefix (default <cv-dir>/cv_seeds_A3)")
    args = ap.parse_args()
    out = args.out or os.path.join(args.cv_dir, "cv_seeds_A3")

    rows = []
    for path in sorted(glob.glob(os.path.join(args.cv_dir, "*_seed*_preds.csv"))):
        m = PAT.match(os.path.basename(path))
        if not m:
            continue
        graph, model, feat, seed = m["graph"], m["model"] or "sage", m["feat"], int(m["seed"])
        if (args.graphs and graph not in args.graphs) or (args.models and model not in args.models) \
                or (args.features and feat not in args.features):
            continue
        r = {"graph": graph, "model": model, "features": feat, "seed": seed, "file": os.path.basename(path)}
        r.update(per_seed_metrics(path, args.thr))
        rows.append(r)
        print(f"  {graph:<18} {model:<5} {feat:<5} seed {seed}: MCC {r['MCC']:.3f} AUROC {r['AUROC']:.3f} "
              f"AUPRC {r['AUPRC']:.3f} BalAcc {r['BalAcc']:.3f} foldMCC {r['foldMCC_mean']:.3f}", flush=True)
    if not rows:
        raise SystemExit(f"no <graph>_cv_[<model>_]<features>_seed<N>_preds.csv files found in {args.cv_dir}")
    per = pd.DataFrame(rows)
    per["_mo"] = per.model.map(MODEL_ORDER)
    per = per.sort_values(["graph", "_mo", "features", "seed"]).drop(columns="_mo").reset_index(drop=True)
    fold_cols = sorted([c for c in per.columns if re.fullmatch(r"fold\d+_MCC", c)], key=lambda c: int(c[4:-4]))

    agg = []
    for (graph, model, feat), g in per.groupby(["graph", "model", "features"], sort=False):
        a = {"graph": graph, "model": model, "features": feat, "n_seeds": len(g),
             "seeds": " ".join(map(str, g.seed.tolist())), "n_nodes": int(g.n_nodes.iloc[0])}
        if g.n_nodes.nunique() > 1:
            print(f"WARNING: {graph} {model} {feat}: the number of evaluated nodes differs between seeds")
        for k in METRICS:
            a[f"{k}_mean"], a[f"{k}_sd"] = float(g[k].mean()), sd(g[k])
        a["foldMCC_mean"], a["foldMCC_sd"] = float(g.foldMCC_mean.mean()), sd(g.foldMCC_mean)
        a["foldMCC_within_sd"] = float(g.foldMCC_sd_within.mean())
        for c in fold_cols:
            a[f"{c}_mean"], a[f"{c}_sd"] = float(g[c].mean()), sd(g[c])
        if len(g) < 2:
            print(f"WARNING: {graph} {model} {feat}: only {len(g)} seed(s); sd is NaN")
        agg.append(a)
    agg = pd.DataFrame(agg)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    agg.to_csv(out + ".csv", index=False, float_format="%.4f")
    per.to_csv(out + "_per_seed.csv", index=False, float_format="%.4f")

    def pm(r, k):
        s = r[f"{k}_sd"]
        return f"{r[f'{k}_mean']:.3f} ± {s:.3f}" if np.isfinite(s) else f"{r[f'{k}_mean']:.3f}"

    lines = [f"Multi-seed genomic-block CV (A3): mean ± sd over seeds (sd ddof=1); pooled held-out metrics on labelled "
             f"nodes with a block; MCC and balanced accuracy at prob >= {args.thr}; fold-wise MCC = mean over the "
             f"folds of each seed, then mean ± sd over seeds (within-seed fold sd in brackets).", "",
             "| graph | model | features | seeds | MCC | AUROC | AUPRC | Bal. acc. | fold-wise MCC |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in agg.iterrows():
        lines.append(f"| {r.graph} | {r.model} | {r.features} | {r.n_seeds} | {pm(r, 'MCC')} | {pm(r, 'AUROC')} | "
                     f"{pm(r, 'AUPRC')} | {pm(r, 'BalAcc')} | {pm(r, 'foldMCC')} [{r.foldMCC_within_sd:.3f}] |")
    with open(out + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines).replace("±", "+/-"))   # ASCII on the console (cp1252-safe); UTF-8 in the .md
    print(f"\nwrote {out}.csv, {out}_per_seed.csv, {out}.md")


if __name__ == "__main__":
    main()
