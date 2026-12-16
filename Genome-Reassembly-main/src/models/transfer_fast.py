"""
transfer_fast.py  --  fast, GPU version of transfer_predictions.py (same outputs, same protocol).

Why it is faster
  1. Everything runs on the GPU (the old train_one never moved tensors to the GPU, so a Colab T4 ran on the CPU).
  2. The 5 fold models are trained ONCE on the training graph alone. The old script retrained the same models for
     every target and every variant, although the training data never changes (only the target's coverage shift does).
  3. Targets are only scored (one forward pass per fold model), not carried through every training epoch.

Protocol is unchanged: the probability of a target node in block group f comes from the model trained without
group f of the training graph (train = three other groups, val = group (f-1)%5, test = f); nodes without a
position get the mean over the 5 models. Output files and names match transfer_predictions.py.

Usage (all targets and both variants in ONE run):
  python -u transfer_fast.py --train-graph-dir graph_21x --apply-graph-dirs graph_42x_cov70 graph_7x_cov70 \
         --features base --variants raw norm --out-dir cv_results
"""
import argparse
import copy
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef, roc_auc_score

from seq_composition_and_breakdown import metrics_at
from train_gnn import GNN, MLP
from transfer_predictions import find_cols, load, to_np


@torch.no_grad()
def predict_dev(model, x, ei):
    model.eval()
    return torch.softmax(model(x, ei), dim=1)[:, 1].cpu().numpy()


def train_fold(kind, x, ei, y, split, args, dev):
    """Same recipe as seq_composition_and_breakdown.train_one, on the GPU, on the training graph only."""
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ok = (y == 0) | (y == 1)
    tr = np.where(ok & (split == 0))[0]
    va = np.where(ok & (split == 1))[0]
    counts = np.bincount(y[tr], minlength=2).astype(np.float32)
    weight = torch.tensor(len(tr) / (2.0 * counts)).to(dev)
    y_t = torch.tensor(y).to(dev)
    tr_t = torch.tensor(tr).to(dev)
    # kind "mlp" / "sage" behave exactly as before; "gcn" / "gat" (used by cv_fast.py --model gcn|gat) build that GNN
    # with args.heads (default 4 = the GNN default) attention heads for GAT.
    model = (MLP(x.shape[1], args.hidden, 2, args.dropout) if kind == "mlp"
             else GNN(kind if kind in ("gcn", "gat") else "sage", x.shape[1], args.hidden, 2, args.dropout,
                      getattr(args, "heads", 4))).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
    # Phase 2 (M1 / M2a, used by cv_fast.py --decision-weight / --select-metric). Absent attributes = the original recipe.
    #   args.node_weight  per-node loss multiplier (np array, len = n nodes) or None. The loss becomes
    #                     sum(w_class * w_node * CE) / sum(w_class * w_node), which equals the class-weighted mean when all w_node = 1.
    #   args.select_metric "mcc" (default) or "decision_auroc": early stopping on val AUROC over the val nodes with
    #                     args.select_mask True (the walker's decision set D); a NaN AUROC counts as -1.
    node_w = getattr(args, "node_weight", None)
    sel = getattr(args, "select_metric", "mcc")
    nw_t = torch.tensor(np.asarray(node_w, dtype=np.float32)).to(dev) if node_w is not None else None
    if sel == "decision_auroc":
        smask = np.asarray(args.select_mask, dtype=bool)
        va_d = va[smask[va]]
        print(f"    early stopping on val decision-set AUROC ({len(va_d):,} of {len(va):,} val nodes)", flush=True)
    best, best_state, bad = -2.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        if nw_t is None:
            loss = F.cross_entropy(model(x, ei)[tr_t], y_t[tr_t], weight=weight)
        else:
            ce = F.cross_entropy(model(x, ei)[tr_t], y_t[tr_t], reduction="none")
            wt = weight[y_t[tr_t]] * nw_t[tr_t]
            loss = (ce * wt).sum() / wt.sum()
        loss.backward()
        opt.step()
        prob = predict_dev(model, x, ei)
        val_mcc = matthews_corrcoef(y[va], (prob[va] >= 0.5).astype(int))
        if sel == "decision_auroc":
            yd = y[va_d]
            score = float(roc_auc_score(yd, prob[va_d])) if len(np.unique(yd)) == 2 else float("nan")
            if not np.isfinite(score):
                score = -1.0
        else:
            score = val_mcc
        if epoch == 1:
            print(f"    first epoch took {time.time() - t0:.1f}s", flush=True)
        if epoch % 10 == 0 or epoch == 1:
            if sel == "decision_auroc":
                print(f"    epoch {epoch:3d} loss {loss.item():.4f} val MCC {val_mcc:.3f} val D-AUROC {score:.3f}", flush=True)
            else:
                print(f"    epoch {epoch:3d} loss {loss.item():.4f} val MCC {val_mcc:.3f}", flush=True)
        if score > best:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"    early stop at epoch {epoch}", flush=True)
                break
    model.load_state_dict(best_state)
    return model, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-graph-dir", required=True)
    ap.add_argument("--apply-graph-dirs", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["raw", "norm"], choices=["raw", "norm"])
    ap.add_argument("--features", default="base", choices=["all", "base"])
    ap.add_argument("--model", default="sage", choices=["sage", "mlp"])
    ap.add_argument("--train-fasta", default="")
    ap.add_argument("--apply-fastas", nargs="*", default=[])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--block-size", type=int, default=5_000_000)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm-min-len", type=int, default=200)
    ap.add_argument("--out-dir", default="cv_results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "(NO GPU: this will be slow)", flush=True)

    fastas = list(args.apply_fastas) + [""] * (len(args.apply_graph_dirs) - len(args.apply_fastas))
    A = load(args.train_graph_dir, args, args.train_fasta)
    Ts = [load(d, args, fa) for d, fa in zip(args.apply_graph_dirs, fastas)]
    jc, jk = find_cols(A)
    for T in Ts:
        assert find_cols(T) == (jc, jk), f"{T['name']}: feature columns differ from the training graph"

    mu_c, sd_c = A["nf"].cov_log.mean(), A["nf"].cov_log.std() + 1e-6
    mu_k, sd_k = A["nf"].kc_log.mean(), A["nf"].kc_log.std() + 1e-6
    med_A = float(np.median(A["nf"].cov_log.values[A["nf"].length.values >= args.norm_min_len]))

    def depth_of(name):
        m = re.search(r"(\d+(?:\.\d+)?)x", name)
        return float(m.group(1)) if m else None

    def delta_for(G, variant):
        if variant == "raw" or G is A:
            return 0.0
        d = float(np.median(G["nf"].cov_log.values[G["nf"].length.values >= args.norm_min_len])) - med_A
        da, dg = depth_of(A["name"]), depth_of(G["name"])
        exp = f" (nominal ln depth ratio {np.log(dg / da):+.3f})" if da and dg else ""
        print(f"  depth shift {G['name']} vs {A['name']}: delta = {d:+.3f}{exp}")
        return d

    def features(G, variant):
        x = to_np(G["x"]).astype(np.float32).copy()
        d = delta_for(G, variant)
        x[:, jc] = (G["nf"].cov_log.values - d - mu_c) / sd_c
        x[:, jk] = (G["nf"].kc_log.values - d - mu_k) / sd_k
        x = torch.tensor(x)
        if G["comp"] is not None:
            x = torch.cat([x, torch.tensor(G["comp"])], dim=1)
        return x

    yA = to_np(A["y"])
    okA = ((yA == 0) | (yA == 1)) & (A["fold"] >= 0)
    print(f"\ntrain graph {A['name']}: {A['n']:,} nodes, labelled with position {okA.sum():,}", flush=True)

    # ---- 1) train the fold models ONCE on the training graph alone (its features do not depend on the variant)
    XA = features(A, "raw").to(dev)
    EIA = A["ei"].to(dev)
    models, a_fold_metrics = [], []
    for f in range(args.folds):
        v = (f - 1) % args.folds
        split = np.full(A["n"], -1, dtype=np.int64)
        split[okA & (A["fold"] == f)] = 2
        split[okA & (A["fold"] == v)] = 1
        split[okA & (A["fold"] != f) & (A["fold"] != v)] = 0
        print(f"\n[fold {f}] train {(split == 0).sum():,}  val {(split == 1).sum():,}  test {(split == 2).sum():,}", flush=True)
        t0 = time.time()
        model, best = train_fold(args.model, XA, EIA, yA, split, args, dev)
        prob = predict_dev(model, XA, EIA)
        te = split == 2
        m = metrics_at(yA[te], prob[te], 0.5)
        a_fold_metrics.append({"fold": f, **m})
        print(f"  in-depth sanity ({A['name']} fold {f}): MCC {m['MCC']:.3f}  AUROC {m['AUROC']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        models.append(model)
        torch.save(model.state_dict(), os.path.join(args.out_dir, f"xfer_model_{A['name']}_{args.features}_fold{f}.pt"))
    del XA, EIA

    # ---- 2) score every target, every variant, with the fold models (forward pass only)
    tag_feat = args.features if args.model == "sage" else f"{args.model}_{args.features}"
    summary = {"train": A["name"], "features": args.features, "seed": args.seed, "variants": {}}
    for variant in args.variants:
        print(f"\n===== variant {variant} =====", flush=True)
        res = {"train_graph_folds": a_fold_metrics, "targets": {}}
        for T in Ts:
            X, EI = features(T, variant).to(dev), T["ei"].to(dev)
            prob_fold = np.stack([predict_dev(m, X, EI) for m in models]).astype(np.float32)
            del X, EI
            fold, y = T["fold"], to_np(T["y"])
            final = prob_fold.mean(axis=0)
            has = fold >= 0
            final[has] = prob_fold[fold[has], np.where(has)[0]]
            ok = ((y == 0) | (y == 1)) & has
            pooled = metrics_at(y[ok], final[ok], 0.5)
            long64 = T["nf"].length.values >= 64
            flags = {str(t): int(((final >= t) & long64).sum()) for t in (0.3, 0.5, 0.7, 0.9)}
            entry = {"pooled_transfer": pooled, "flagged_nodes_len64": flags}
            ref = os.path.join(args.out_dir, f"{T['name']}_cv_{tag_feat}_preds.csv")
            if os.path.exists(ref):
                rp = pd.read_csv(ref).set_index("id").loc[T["nf"]["id"].values]
                rprob = rp["prob"].values
                entry["pooled_in_depth_cv"] = metrics_at(y[ok], rprob[ok], 0.5)
                entry["flagged_nodes_len64_in_depth_cv"] = {str(t): int(((rprob >= t) & long64).sum()) for t in (0.3, 0.5, 0.7, 0.9)}
            res["targets"][T["name"]] = entry
            out = f"{T['name']}_xfer_{A['name']}_{variant}_{tag_feat}_preds.csv"
            pd.DataFrame({"id": T["nf"]["id"].values, "prob": final, "label": y, "fold": fold,
                          "label_src": T["labs"]["label_src"].values}).to_csv(os.path.join(args.out_dir, out), index=False)
            print(f"\n{T['name']} [{variant}] transfer from {A['name']}: MCC {pooled['MCC']:.3f}  AUROC {pooled['AUROC']:.3f}  "
                  f"unique R {pooled['unique_R']:.3f}  repeat R {pooled['repeat_R']:.3f}")
            if "pooled_in_depth_cv" in entry:
                r = entry["pooled_in_depth_cv"]
                print(f"   in-depth CV on {T['name']}:        MCC {r['MCC']:.3f}  AUROC {r['AUROC']:.3f}  "
                      f"unique R {r['unique_R']:.3f}  repeat R {r['repeat_R']:.3f}")
            print(f"   flagged nodes (>=64 bp) at thr 0.3/0.5/0.7/0.9: {list(flags.values())}"
                  + (f"   in-depth: {list(entry['flagged_nodes_len64_in_depth_cv'].values())}" if "flagged_nodes_len64_in_depth_cv" in entry else ""))
            print(f"   wrote {out}", flush=True)
        summary["variants"][variant] = res

    with open(os.path.join(args.out_dir, f"xfer_{A['name']}_{tag_feat}_{'-'.join(args.variants)}_{'-'.join(T['name'] for T in Ts)}_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print("\nDone. Next: assemble with each transferred preds file (run_transfer_assembly.sh) and compare at matched N50.")


if __name__ == "__main__":
    main()
