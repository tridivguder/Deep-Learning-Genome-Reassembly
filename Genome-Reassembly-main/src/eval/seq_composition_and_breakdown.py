"""
seq_composition_and_breakdown.py

Two things in one script, for a graph folder made by build_graph_and_labels.py.

1) Sequence-composition ablation (does the graph add anything beyond base
   composition?). Each unitig gets its canonical k-mer frequency vector computed
   from its own sequence (reference-free). Four configurations are trained:

       mlp_seq   composition + length                      no graph links
       sage_seq  composition + length                      GraphSAGE message passing
       mlp_all   composition + the 7 standard features     no graph links
       sage_all  composition + the 7 standard features     GraphSAGE message passing

   Compare them with each other and with the earlier 7-feature MLP / GraphSAGE.

2) For every configuration: decision-threshold tuning on the validation split,
   and a breakdown of test accuracy by label source and by RepeatMasker repeat
   class and family.

Usage (inside the gnn environment, from the folder holding train_gnn.py)
  python seq_composition_and_breakdown.py --graph-dir graph_21x --fasta reads21.unitigs.fa
  python seq_composition_and_breakdown.py --graph-dir graph_21x --fasta reads21.unitigs.fa --configs mlp_seq mlp_all

Outputs go to --out-dir (default seq_results): one JSON, one predictions CSV and
one breakdown CSV per configuration.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (matthews_corrcoef, precision_recall_fscore_support,
                             roc_auc_score)

from train_gnn import GNN, MLP, load_graph, predict

LUT = np.full(256, 255, dtype=np.uint8)
for _i, _b in enumerate(b"ACGT"):
    LUT[_b] = _i
    LUT[_b + 32] = _i  # lowercase


def canon_table(k):
    """Map every k-mer index to the id of its canonical (strand-neutral) class."""
    n = 4 ** k
    rc = np.zeros(n, dtype=np.int64)
    for i in range(n):
        x, r = i, 0
        for _ in range(k):
            r = r * 4 + (3 - (x % 4))
            x //= 4
        rc[i] = r
    canon = np.minimum(np.arange(n), rc)
    uniq, comp_id = np.unique(canon, return_inverse=True)
    return comp_id.astype(np.int64), len(uniq)


def seq_features(seq, k, comp_id, ncls):
    a = LUT[np.frombuffer(seq.encode(), dtype=np.uint8)]
    L = a.size
    out = np.zeros(ncls, dtype=np.float32)
    if L < k:
        return out
    bad = a == 255
    a = np.where(bad, 0, a).astype(np.int64)
    nw = L - k + 1
    idx = np.zeros(nw, dtype=np.int64)
    for j in range(k):
        idx = idx * 4 + a[j:j + nw]
    if bad.any():
        c = np.concatenate([[0], np.cumsum(bad)])
        idx = idx[(c[k:k + nw] - c[:nw]) == 0]
    if idx.size == 0:
        return out
    cnt = np.bincount(comp_id[idx], minlength=ncls)
    return (cnt / cnt.sum()).astype(np.float32)


def compute_composition(fasta, ids, k):
    id2row = {int(i): r for r, i in enumerate(ids)}
    comp_id, ncls = canon_table(k)
    X = np.zeros((len(ids), ncls), dtype=np.float32)
    cur, parts, done = None, [], 0

    def flush():
        if cur is not None and cur in id2row:
            X[id2row[cur]] = seq_features("".join(parts), k, comp_id, ncls)

    with open(fasta) as f:
        for line in f:
            if line.startswith(">"):
                flush()
                done += 1
                if done % 500_000 == 0:
                    print(f"    composition: {done:,} unitigs", flush=True)
                cur, parts = int(line[1:].split()[0]), []
            else:
                parts.append(line.strip())
    flush()
    return X


def get_composition(graph_dir, fasta, k):
    ids = pd.read_csv(os.path.join(graph_dir, "nodes_features.csv"), usecols=["id"])["id"].values
    cache = os.path.join(graph_dir, f"seqcomp_k{k}.npy")
    if os.path.exists(cache):
        X = np.load(cache)
        if X.shape[0] == len(ids):
            print(f"Loaded cached composition features {X.shape} from {cache}")
            return X
    if not fasta:
        raise SystemExit("--fasta is required the first time (to compute composition features)")
    print(f"Computing canonical {k}-mer composition from {fasta} ...", flush=True)
    t0 = time.time()
    X = compute_composition(fasta, ids, k)
    np.save(cache, X)
    print(f"  done in {time.time() - t0:.0f}s, shape {X.shape}, cached to {cache}")
    return X


def metrics_at(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, labels=[0, 1], zero_division=0)
    return {"thr": float(thr), "unique_P": p[0], "unique_R": r[0], "unique_F1": f[0],
            "repeat_P": p[1], "repeat_R": r[1], "repeat_F1": f[1],
            "MCC": matthews_corrcoef(y_true, pred), "AUROC": roc_auc_score(y_true, prob)}


def best_threshold(y_val, p_val):
    best_m, best_t = -2.0, 0.5
    for t in np.arange(0.05, 0.951, 0.05):
        m = matthews_corrcoef(y_val, (p_val >= t).astype(int))
        if m > best_m:
            best_m, best_t = m, float(t)
    return best_t


def train_one(kind, x, ei, y, split, args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ok = (y == 0) | (y == 1)
    tr = np.where(ok & (split == 0))[0]
    va = np.where(ok & (split == 1))[0]
    counts = np.bincount(y[tr], minlength=2).astype(np.float32)
    weight = torch.tensor(len(tr) / (2.0 * counts))
    y_t, tr_t = torch.tensor(y), torch.tensor(tr)
    model = (MLP(x.shape[1], args.hidden, 2, args.dropout) if kind == "mlp"
             else GNN("sage", x.shape[1], args.hidden, 2, args.dropout))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    best, best_state, bad = -2.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, ei)[tr_t], y_t[tr_t], weight=weight)
        loss.backward()
        opt.step()
        prob = predict(model, x, ei)
        val_mcc = matthews_corrcoef(y[va], (prob[va] >= 0.5).astype(int))
        if epoch == 1:
            print(f"    first epoch took {time.time() - t0:.1f}s", flush=True)
        if epoch % 10 == 0 or epoch == 1:
            print(f"    epoch {epoch:3d} loss {loss.item():.4f} val MCC {val_mcc:.3f}", flush=True)
        if val_mcc > best:
            best, best_state, bad = val_mcc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"    early stop at epoch {epoch}", flush=True)
                break
    model.load_state_dict(best_state)
    return predict(model, x, ei), best


def breakdown(labs, prob, te, thr):
    d = labs.iloc[te].copy()
    d["pred"] = (prob[te] >= thr).astype(int)
    d["correct"] = (d["pred"] == d["label"]).astype(float)
    rows = []
    for src, g in d.groupby("label_src"):
        rows.append({"level": "label_source", "group": src, "n": len(g),
                     "frac_correct": g.correct.mean()})
    rep = d[(d.label == 1) & (d.rep_family != "")].copy()
    rep["rep_class"] = rep.rep_family.str.split("/").str[0]
    for cls, g in rep.groupby("rep_class"):
        rows.append({"level": "repeat_class", "group": cls, "n": len(g),
                     "frac_correct": g.correct.mean()})
    top = rep.rep_family.value_counts().head(25).index
    for fam in top:
        g = rep[rep.rep_family == fam]
        rows.append({"level": "repeat_family", "group": fam, "n": len(g),
                     "frac_correct": g.correct.mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-dir", required=True)
    ap.add_argument("--fasta", default="", help="BCALM unitig FASTA (needed once; features are cached)")
    ap.add_argument("--k", type=int, default=3,
                    help="k-mer size for composition (3 -> 32 features; 4 -> 136, needs more memory)")
    ap.add_argument("--configs", nargs="+", default=["mlp_seq", "sage_seq", "mlp_all", "sage_all"],
                    choices=["mlp_seq", "sage_seq", "mlp_all", "sage_all"])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="seq_results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    graph = os.path.basename(os.path.normpath(args.graph_dir))

    x7, ei, y, split = load_graph(args.graph_dir)
    comp = get_composition(args.graph_dir, args.fasta, args.k)
    comp = (comp - comp.mean(0)) / (comp.std(0) + 1e-6)  # label-free standardisation
    comp_t = torch.tensor(comp)
    feats = {"seq": torch.cat([x7[:, :1], comp_t], dim=1),  # len_log + composition
             "all": torch.cat([x7, comp_t], dim=1)}
    print(f"Graph: {x7.shape[0]:,} nodes; seq features {feats['seq'].shape[1]}, "
          f"all features {feats['all'].shape[1]}")

    labs = pd.read_csv(os.path.join(args.graph_dir, "nodes_labels.csv"), low_memory=False)
    ids = pd.read_csv(os.path.join(args.graph_dir, "nodes_features.csv"), usecols=["id"])["id"].values
    labs = labs.set_index("id").loc[ids].reset_index()
    labs["rep_family"] = labs["rep_family"].fillna("").astype(str)

    ok = (y == 0) | (y == 1)
    va = np.where(ok & (split == 1))[0]
    te = np.where(ok & (split == 2))[0]
    summary = []
    for cfg in args.configs:
        kind, fs = cfg.split("_")
        print(f"\n[{cfg}]", flush=True)
        prob, best_val = train_one(kind, feats[fs], ei, y, split, args)
        thr = best_threshold(y[va], prob[va])
        res = {"config": cfg, "graph": graph, "seed": args.seed, "k": args.k,
               "val_at_0.5": metrics_at(y[va], prob[va], 0.5),
               "test_at_0.5": metrics_at(y[te], prob[te], 0.5),
               "test_at_tuned": metrics_at(y[te], prob[te], thr), "tuned_thr": thr}
        for key in ("test_at_0.5", "test_at_tuned"):
            m = res[key]
            print(f"  {key:14s} thr {m['thr']:.2f} | unique P/R {m['unique_P']:.3f}/{m['unique_R']:.3f}"
                  f" | repeat P/R {m['repeat_P']:.3f}/{m['repeat_R']:.3f}"
                  f" | MCC {m['MCC']:.3f} | AUROC {m['AUROC']:.3f}")
        bd = breakdown(labs, prob, te, 0.5)
        print("  fraction of test nodes classified correctly (threshold 0.5):")
        print(bd[bd.level != "repeat_family"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        tag = f"{graph}_{cfg}_seed{args.seed}"
        with open(os.path.join(args.out_dir, tag + ".json"), "w") as f:
            json.dump(res, f, indent=2, default=float)
        bd.to_csv(os.path.join(args.out_dir, tag + "_breakdown.csv"), index=False)
        keep = np.concatenate([va, te])
        pd.DataFrame({"id": ids[keep], "split": split[keep], "label": y[keep],
                      "prob": prob[keep]}).to_csv(os.path.join(args.out_dir, tag + "_preds.csv"),
                                                  index=False)
        summary.append((cfg, res["test_at_0.5"]["MCC"], res["test_at_0.5"]["AUROC"],
                        res["test_at_tuned"]["MCC"], thr))

    print("\nSummary (test split)")
    print(f"{'config':10s} {'MCC@0.5':>8s} {'AUROC':>7s} {'MCC@tuned':>10s} {'thr':>5s}")
    for cfg, m, a, mt, t in summary:
        print(f"{cfg:10s} {m:8.3f} {a:7.3f} {mt:10.3f} {t:5.2f}")


if __name__ == "__main__":
    main()
