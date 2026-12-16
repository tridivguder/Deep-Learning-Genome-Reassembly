# NOTE: transfer_fast.py is the canonical version. This script retrains all 5 fold models per variant (raw/norm); transfer_fast.py trains once and reuses them (half the cost).
"""
transfer_predictions.py

Cross-depth transfer of the node (repeat/unique) classifier.

Question: if the classifier is trained on one sequencing depth (default 21x), do its
predictions still work on graphs built from another depth (42x, 7x) without retraining,
and does that carry through to the assembly test?

Honesty rule (same as block_cv_predictions.py): the probability of a target node in genomic
block group f comes from a model trained WITHOUT block group f of the training graph
(train = three other groups, val = group (f-1)%5, test = f). Nodes without a position get the
mean over the 5 models. So transferred predictions are directly usable as --preds for
repeat_aware_walker.py / run_tradeoff.sh.

How it reuses your code: train_one() is called unchanged on a DISJOINT UNION of the training
graph and the target graph(s). GraphSAGE only passes messages along edges, so the graphs
do not interact; target nodes get split = -1 (never in the loss), and train_one returns
a probability for every node of the union, which we slice back into the target graphs.

Depth handling (the only thing that differs between the two variants):
  raw  : cov_log and kc_log are scaled with the TRAINING graph's mean/std. A 7x graph therefore
         looks "low coverage" to a model that learned what 21x repeats look like.
  norm : both are first shifted by delta = median(cov_log of unitigs >= --norm-min-len in the
         target) - same median in the training graph, then scaled as above. This removes the
         overall depth shift (cov_log is log1p, so the shift is approximately log(depth ratio)).
         It cannot fix features whose shape changes with depth (degrees, error unitigs).

Usage
  python transfer_predictions.py --train-graph-dir graph_21x --apply-graph-dirs graph_42x graph_7x \\
         --apply-fastas reads42.unitigs.fa reads7.unitigs.fa      # FASTAs only needed where the composition cache is missing
Output (--out-dir, default cv_results), per target T and variant V:
  T_xfer_<train>_<V>_<features>_preds.csv   id, prob, label, fold, label_src   (walker format)
  xfer_<train>_<features>_<variants>_summary.json  metrics and flag counts for everything
Needs: torch, pandas, numpy, scikit-learn, plus your seq_composition_and_breakdown.py / train_gnn.py
"""
import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch

from seq_composition_and_breakdown import get_composition, metrics_at, train_one
from train_gnn import load_graph


def to_np(a):
    return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)


def cat1(a, b):
    return torch.cat([a, b]) if torch.is_tensor(a) else np.concatenate([a, b])


def load(gdir, args, fasta=""):
    x, ei, y, _ = load_graph(gdir)
    nf = pd.read_csv(os.path.join(gdir, "nodes_features.csv"))
    labs = pd.read_csv(os.path.join(gdir, "nodes_labels.csv"), low_memory=False)
    labs = labs.set_index("id").loc[nf["id"].values].reset_index()
    pos = labs["ref_pos"].values.astype(np.int64)
    fold = np.where(pos >= 0, (pos // args.block_size) % args.folds, -1)
    comp = None
    if args.features == "all":
        comp = get_composition(gdir, fasta, args.k)
        comp = ((comp - comp.mean(0)) / (comp.std(0) + 1e-6)).astype(np.float32)
    assert x.shape[0] == len(nf), f"{gdir}: load_graph rows ({x.shape[0]}) != nodes_features.csv rows ({len(nf)})"
    assert torch.is_tensor(ei) and ei.dim() == 2 and ei.shape[0] == 2, \
        "edge_index is not a 2 x E tensor; the node offset in the union needs that format"
    return dict(name=os.path.basename(os.path.normpath(gdir)), x=x, ei=ei, y=y, nf=nf, labs=labs,
                fold=fold, comp=comp, n=len(nf))


def find_cols(G):
    """Which columns of x are cov_log and kc_log? (found by correlation with nodes_features.csv)"""
    xn = to_np(G["x"])
    idx = np.random.default_rng(0).choice(G["n"], min(G["n"], 200_000), replace=False)
    names = ["len_log", "kc_log", "cov_log", "gc", "deg_total"]
    corr = np.zeros((len(names), xn.shape[1]))
    for i, nm in enumerate(names):
        v = G["nf"][nm].values[idx]
        for j in range(xn.shape[1]):
            a = xn[idx, j]
            if a.std() > 0 and v.std() > 0:
                corr[i, j] = abs(np.corrcoef(a, v)[0, 1])
    print(f"[{G['name']}] |corr| of x columns with nodes_features.csv:")
    print(pd.DataFrame(corr, index=names).round(3).to_string())
    jc, jk = int(corr[2].argmax()), int(corr[1].argmax())
    ok = jc != jk and corr[2, jc] > 0.99 and corr[1, jk] > 0.99 and corr[2, jc] > corr[1, jc] and corr[1, jk] > corr[2, jk]
    if not ok:
        raise SystemExit("could not identify the cov_log / kc_log columns of x unambiguously (see table above). "
                         "load_graph may transform them; tell me the feature order and I will hard-code it.")
    print(f"  -> cov_log = x[:, {jc}], kc_log = x[:, {jk}]   (column mean/std: "
          f"{xn[:, jc].mean():.3f}/{xn[:, jc].std():.3f})")
    return jc, jk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-graph-dir", required=True)
    ap.add_argument("--apply-graph-dirs", nargs="+", required=True,
                    help="more than one target = one union (less training, more memory); run them one by one if RAM is tight")
    ap.add_argument("--variants", nargs="+", default=["raw", "norm"], choices=["raw", "norm"])
    ap.add_argument("--features", default="all", choices=["all", "base"])
    ap.add_argument("--model", default="sage", choices=["sage", "mlp"])
    ap.add_argument("--train-fasta", default="", help="unitig FASTA of the training graph (only if its seqcomp_k3.npy cache is missing)")
    ap.add_argument("--apply-fastas", nargs="*", default=[],
                    help="unitig FASTAs of the target graphs, SAME ORDER as --apply-graph-dirs "
                         "(needed only for graphs without a seqcomp_k3.npy cache; use '' or an existing path for the others)")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--block-size", type=int, default=5_000_000)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm-min-len", type=int, default=200,
                    help="unitigs at least this long (mostly genomic) are used to estimate the depth shift")
    ap.add_argument("--out-dir", default="cv_results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    fastas = list(args.apply_fastas) + [""] * (len(args.apply_graph_dirs) - len(args.apply_fastas))
    A = load(args.train_graph_dir, args, args.train_fasta)
    Ts = [load(d, args, fa) for d, fa in zip(args.apply_graph_dirs, fastas)]
    jc, jk = find_cols(A)
    for T in Ts:
        assert find_cols(T) == (jc, jk), f"{T['name']}: feature columns differ from the training graph"

    mu_c, sd_c = A["nf"].cov_log.mean(), A["nf"].cov_log.std() + 1e-6
    mu_k, sd_k = A["nf"].kc_log.mean(), A["nf"].kc_log.std() + 1e-6
    long_A = A["nf"].length.values >= args.norm_min_len
    med_A = float(np.median(A["nf"].cov_log.values[long_A]))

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

    # labelled-with-position mask and fold ids of the training graph
    yA = to_np(A["y"])
    okA = ((yA == 0) | (yA == 1)) & (A["fold"] >= 0)
    print(f"\ntrain graph {A['name']}: {A['n']:,} nodes, labelled with position {okA.sum():,}")
    for T in Ts:
        yT = to_np(T["y"])
        print(f"target {T['name']}: {T['n']:,} nodes, labelled with position {(((yT == 0) | (yT == 1)) & (T['fold'] >= 0)).sum():,}")

    offs = np.cumsum([0, A["n"]] + [T["n"] for T in Ts])
    EI = torch.cat([A["ei"]] + [T["ei"] + int(offs[i + 1]) for i, T in enumerate(Ts)], dim=1)
    Y = A["y"]
    for T in Ts:
        Y = cat1(Y, T["y"])

    summary = {"train": A["name"], "features": args.features, "seed": args.seed, "variants": {}}
    tag_feat = args.features if args.model == "sage" else f"{args.model}_{args.features}"
    for variant in args.variants:
        print(f"\n===== variant {variant} =====")
        X = torch.cat([features(A, variant)] + [features(T, variant) for T in Ts])
        prob_fold = [np.zeros((args.folds, T["n"]), dtype=np.float32) for T in Ts]
        a_fold_metrics = []
        for f in range(args.folds):
            v = (f - 1) % args.folds
            splitA = np.full(A["n"], -1, dtype=np.int64)
            splitA[okA & (A["fold"] == f)] = 2
            splitA[okA & (A["fold"] == v)] = 1
            splitA[okA & (A["fold"] != f) & (A["fold"] != v)] = 0
            split = np.concatenate([splitA, np.full(int(offs[-1] - A["n"]), -1, dtype=np.int64)])
            print(f"\n[{variant} fold {f}] train {(splitA == 0).sum():,}  val {(splitA == 1).sum():,}  test {(splitA == 2).sum():,}",
                  flush=True)
            t0 = time.time()
            prob, best = train_one(args.model, X, EI, Y, split, args)
            prob = np.asarray(prob)
            te = splitA == 2
            m = metrics_at(yA[te], prob[:A["n"]][te], 0.5)
            a_fold_metrics.append({"fold": f, **m})
            print(f"  in-depth sanity ({A['name']} fold {f}): MCC {m['MCC']:.3f}  AUROC {m['AUROC']:.3f}  ({time.time() - t0:.0f}s)")
            for i in range(len(Ts)):
                prob_fold[i][f] = prob[int(offs[i + 1]):int(offs[i + 2])]

        res = {"train_graph_folds": a_fold_metrics, "targets": {}}
        for i, T in enumerate(Ts):
            fold, y = T["fold"], to_np(T["y"])
            final = prob_fold[i].mean(axis=0)
            has = fold >= 0
            final[has] = prob_fold[i][fold[has], np.where(has)[0]]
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
            print(f"   wrote {out}")
        summary["variants"][variant] = res

    with open(os.path.join(args.out_dir, f"xfer_{A['name']}_{tag_feat}_{'-'.join(args.variants)}_{'-'.join(T['name'] for T in Ts)}_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print("\nNext: assemble with each transferred preds file (run_transfer_assembly.sh) and compare at matched N50.")


if __name__ == "__main__":
    main()
