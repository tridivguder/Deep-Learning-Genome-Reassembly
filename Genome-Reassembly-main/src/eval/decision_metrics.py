"""
decision_metrics.py -- node-classifier metrics restricted to the nodes the walker actually decides on (M1, Phase 2).

The repeat-aware walker only acts on a prediction for a unitig that is
  (1) at least --min-len bp long (repeat_aware_walker.py --min-len 64: shorter unitigs are never blocked), and
  (2) at a junction: one of its two ends has > 1 link, or a neighbour's end facing it has > 1 alternative
      (repeat_aware_walker.py --decision-only; a flagged unitig in a purely linear chain is left walkable).
That set is the decision set D. Node-level MCC over all labelled nodes mixes D with nodes whose prediction never
changes a join, which is one candidate explanation of why MCC rankings reverse at assembly level.

The BCALM FASTA is read with the walker's own parse(); at_junction() below is the walker's nested at_junction (L183-191)
copied verbatim (it is a closure inside the walker's main(), so it cannot be imported).

For every preds file (id, prob, label[, fold]) the metrics are computed on these subsets of the labelled nodes
(label in {0,1}, and fold >= 0 when a fold column exists = the held-out block-CV nodes, as in cv_fast.py's pooled metric):
  all      every labelled node
  long     labelled nodes with length >= --min-len
  D        labelled nodes in the decision set (long and at a junction)
  nonD     long labelled nodes NOT at a junction (predictions there only break contigs)
Metrics: n, repeat share, AUROC, AP (repeat = positive class), and MCC / balanced accuracy at each --thr.
share_of_labelled = n(subset) / n(all); share_of_long = n(subset) / n(long).

Usage
  python decision_metrics.py --unitigs work42/reads42.unitigs.fa \
         --preds sage=cv_results_42x70/graph_42x_cvs_base_preds.csv gbm=cv_gbm/gbm_nohomology_preds.csv \
         --thr 0.1,0.3,0.5,0.7,0.9,0.97,0.99 --out phase2_selection/decision_metrics_42x.csv
  --preds items are name=path or a bare path (name = file name without _preds.csv / .csv).
Output CSV: one row per (name, subset, thr). Threshold-free metrics (AUROC, AP) repeat on every thr row.

Library use (cv_fast.py --decision-weight / --select-metric):
  decision_mask(ids, unitigs_fasta, min_len=64) -> bool array aligned to ids (True = node in D)

Needs: numpy, pandas, scikit-learn
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, matthews_corrcoef,
                             roc_auc_score)

try:
    from repeat_aware_walker import flip, parse
except ImportError:   # repo layout (src/eval next to src/assembly) when the scripts are not linked into one folder
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assembly"))
    from repeat_aware_walker import flip, parse


def at_junction(n, out):
    """The walker's --decision-only test (repeat_aware_walker.py main(), at_junction), verbatim except that `out` is an argument."""
    for o in "+-":
        nb = out.get((n, o), ())
        if len(nb) > 1:
            return True
        for v, sv in nb:
            if len(out.get((v, flip(sv)), ())) > 1:
                return True
    return False


def load_graph(unitigs):
    """(length dict, oriented-link dict) from the BCALM FASTA, via the walker's parse()."""
    seq, _km, out = parse(unitigs)
    return {n: len(s) for n, s in seq.items()}, out


def decision_flags(ids, lengths, out, min_len=64):
    """(long, junction) bool arrays aligned to ids. Ids absent from the FASTA get length 0 and junction False."""
    ids = [int(i) for i in ids]
    long_ = np.array([lengths.get(i, 0) >= min_len for i in ids], dtype=bool)
    junc = np.array([at_junction(i, out) if i in lengths else False for i in ids], dtype=bool)
    return long_, junc


def decision_mask(ids, unitigs, min_len=64):
    """True where the node is in the decision set D = {len >= min_len and at_junction} of the walker."""
    lengths, out = load_graph(unitigs)
    long_, junc = decision_flags(ids, lengths, out, min_len)
    return long_ & junc


def _metrics(y, p, thrs):
    base = {"n": int(len(y)), "repeat_share": float(y.mean()) if len(y) else float("nan")}
    two = len(y) > 0 and len(np.unique(y)) == 2
    base["AUROC"] = float(roc_auc_score(y, p)) if two else float("nan")
    base["AP"] = float(average_precision_score(y, p)) if two else float("nan")
    rows = []
    for t in thrs:
        r = dict(base, thr=t)
        if len(y):
            pr = (p >= t).astype(int)
            r["MCC"] = float(matthews_corrcoef(y, pr))
            r["BalAcc"] = float(balanced_accuracy_score(y, pr)) if two else float("nan")
            r["flagged_share"] = float(pr.mean())
        else:
            r["MCC"] = r["BalAcc"] = r["flagged_share"] = float("nan")
        rows.append(r)
    return rows


def split_named(item):
    if "=" in item and not os.path.exists(item):
        name, path = item.split("=", 1)
        return name, path
    b = os.path.basename(item)
    for suf in ("_preds.csv", ".csv"):
        if b.endswith(suf):
            b = b[: -len(suf)]
            break
    return b, item


def evaluate(name, path, lengths, out, min_len, thrs):
    d = pd.read_csv(path)
    keep = d.label.isin([0, 1]).to_numpy().copy()
    if "fold" in d.columns:
        keep &= d.fold.to_numpy() >= 0
    d = d[keep]
    y, p = d.label.values.astype(int), d.prob.values.astype(float)
    long_, junc = decision_flags(d.id.values, lengths, out, min_len)
    missing = int(sum(1 for i in d.id.values.tolist() if int(i) not in lengths))
    if missing:
        print(f"WARNING {name}: {missing:,} labelled ids are not in the unitig FASTA (treated as short, non-junction)",
              file=sys.stderr, flush=True)
    subsets = {"all": np.ones(len(y), bool), "long": long_, "D": long_ & junc, "nonD": long_ & ~junc}
    n_all, n_long = len(y), int(long_.sum())
    rows = []
    for s, m in subsets.items():
        for r in _metrics(y[m], p[m], thrs):
            r.update({"name": name, "preds": path, "subset": s,
                      "share_of_labelled": r["n"] / n_all if n_all else float("nan"),
                      "share_of_long": r["n"] / n_long if n_long else float("nan")})
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Node metrics on all labelled nodes vs on the walker's decision set D.")
    ap.add_argument("--unitigs", required=True, help="BCALM unitig FASTA (the one the walker reads)")
    ap.add_argument("--preds", nargs="+", required=True, help="preds CSVs (id, prob, label[, fold]); name=path or path")
    ap.add_argument("--min-len", type=int, default=64, help="walker --min-len (default 64)")
    ap.add_argument("--thr", default="0.5", help="comma list of thresholds for MCC / balanced accuracy (default 0.5)")
    ap.add_argument("--out", required=True, help="output CSV")
    args = ap.parse_args()
    thrs = [float(t) for t in args.thr.split(",") if t.strip()]

    lengths, out = load_graph(args.unitigs)
    n_long = sum(1 for v in lengths.values() if v >= args.min_len)
    n_d = sum(1 for n, v in lengths.items() if v >= args.min_len and at_junction(n, out))
    print(f"{len(lengths):,} unitigs; {n_long:,} >= {args.min_len} bp; decision set D (>= {args.min_len} bp and at a junction): "
          f"{n_d:,} ({100 * n_d / max(n_long, 1):.1f}% of the long unitigs)", flush=True)

    rows = []
    for item in args.preds:
        name, path = split_named(item)
        rows += evaluate(name, path, lengths, out, args.min_len, thrs)
    cols = ["name", "subset", "thr", "n", "share_of_labelled", "share_of_long", "repeat_share", "AUROC", "AP", "MCC",
            "BalAcc", "flagged_share", "preds"]
    df = pd.DataFrame(rows)[cols]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out, index=False)

    t0 = 0.5 if 0.5 in thrs else thrs[0]
    v = df[df.thr == t0]
    print(f"\nname        subset      n   share  repeat  AUROC     AP  MCC@{t0:g}")
    for _, r in v.iterrows():
        print(f"{r['name']:<10} {r.subset:<5} {r.n:>9,} {r.share_of_labelled:6.3f}  {r.repeat_share:6.3f} "
              f"{r.AUROC:6.3f} {r.AP:6.3f} {r.MCC:7.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
