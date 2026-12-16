"""
cv_fast.py -- GPU version of block_cv_predictions.py (GraphSAGE or MLP, --features base or all).
Same protocol as block_cv_predictions.py: block group = (ref_pos // block_size) % folds; test = group f,
val = group (f-1)%folds (early stopping only), train = the rest; a node's final probability comes from the model
that never saw its block's labels; nodes without a position get the mean over the fold models.
Output (in --out-dir): <graph>_cv_<features>_preds.csv (id, prob, label, fold, label_src) and ..._summary.json.

Usage (Colab, from the folder that holds the graph folders and the scripts):
  python -u cv_fast.py --graph-dir graph_42x_cov70 --features base --out-dir cv_results

Multi-seed block CV (A3; all new flags -- without them the behaviour and the output files are unchanged):
  python -u cv_fast.py --graph-dir graph_42x_cov70 --model gat --seeds 0,1,2,3,4 --deterministic --resume
  --seeds 0,1,2,3,4  loop over seeds in ONE process (the graph is loaded once); outputs get a _seed<N> suffix:
                     <tag>_seed<N>_preds.csv and <tag>_seed<N>_summary.json (tag as below).
  --deterministic    cudnn.deterministic=True, cudnn.benchmark=False, use_deterministic_algorithms(True, warn_only=True),
                     CUBLAS_WORKSPACE_CONFIG=:4096:8. PyG scatter ops on CUDA have no deterministic kernel and only
                     warn, so small run-to-run noise can remain for the GNNs.
  --resume           per-(seed, fold) checkpoints in <out-dir>/ckpt/<tag>_seed<N>_fold<f>.npy (+ .json with the
                     fold metrics and settings); a (seed, fold) whose checkpoint exists and was made with the same
                     settings is not retrained (Colab preemption). Checkpoints are written whenever --resume or
                     --seeds is given.
  Recipe: --epochs 300 --patience 30 (the defaults) = the "300/30" recipe of the plan (E3).
  Models: sage (tag <graph>_cv_<features>), mlp / gcn / gat (tag <graph>_cv_<model>_<features>); gat uses --heads.

Phase 2 (M1 / M2a; new flags, the defaults give the behaviour above, byte for byte):
  --decision-weight W   multiply the loss weight of training nodes in the walker's decision set D (>= --decision-min-len bp
                        and at a junction, src/eval/decision_metrics.py) by W (default 1 = unchanged). Labels and splits
                        do not change.
  --select-metric M     mcc (default) or decision_auroc = early stopping on the val fold's AUROC restricted to D.
  --unitigs FASTA       BCALM unitig FASTA of the graph (needed when W != 1 or M != mcc; graph node ids are unitig ids).
  With a non-default setting the graph part of the tag gets a suffix, e.g. graph_42x_cov70_dw3_seldauroc_cv_base_seed0_preds.csv,
  so default outputs are never overwritten and aggregate_cv_seeds.py lists each setting as its own "graph" row. The settings
  also enter the --resume checkpoint config, so a changed setting retrains. Per-fold metrics then also hold D_AUROC / D_MCC.
"""
import argparse, json, os, time
import numpy as np, pandas as pd, torch

from seq_composition_and_breakdown import get_composition, metrics_at
from train_gnn import load_graph
from transfer_fast import train_fold, predict_dev


def _ckpt_paths(args, base_tag, seed, f):
    base = os.path.join(args.out_dir, "ckpt", f"{base_tag}_seed{seed}_fold{f}")
    return base + ".npy", base + ".json"


def _ckpt_config(args, seed):
    """Settings a fold checkpoint must match to be reused by --resume."""
    cfg = {"graph_dir": os.path.basename(os.path.normpath(args.graph_dir)), "features": args.features,
           "model": args.model, "k": args.k, "folds": args.folds, "block_size": args.block_size,
           "hidden": args.hidden, "heads": args.heads, "dropout": args.dropout, "lr": args.lr,
           "epochs": args.epochs, "patience": args.patience, "seed": seed,
           "deterministic": bool(args.deterministic)}
    if _phase2(args):   # only non-default settings enter the config, so Phase 1 checkpoints still resume
        cfg.update({"decision_weight": args.decision_weight, "select_metric": args.select_metric,
                    "decision_min_len": args.decision_min_len, "unitigs": os.path.basename(args.unitigs)})
    return cfg


def _phase2(args):
    return args.decision_weight != 1.0 or args.select_metric != "mcc"


def _phase2_suffix(args):
    if not _phase2(args):
        return ""
    s = f"_dw{args.decision_weight:g}" if args.decision_weight != 1.0 else ""
    return s + ("_seldauroc" if args.select_metric == "decision_auroc" else "")


def run_seed(args, seed, dev, graph, xd, eid, y, ids, labs, fold, ok, multi, dmask=None):
    """One full block-CV run (all folds) for one seed. multi=False reproduces the original single-seed outputs.
    dmask: bool array (decision set D) when a Phase 2 setting is active, else None (original behaviour)."""
    sargs = argparse.Namespace(**vars(args))
    sargs.seed = seed                      # train_fold seeds torch / numpy from args.seed
    gtag = graph + _phase2_suffix(args)
    if dmask is not None:                  # read by transfer_fast.train_fold; absent attributes = the original recipe
        sargs.node_weight = (np.where(dmask, args.decision_weight, 1.0).astype(np.float32)
                             if args.decision_weight != 1.0 else None)
        sargs.select_metric = args.select_metric
        sargs.select_mask = dmask
    base_tag = f"{gtag}_cv_{args.features}" if args.model == "sage" else f"{gtag}_cv_{args.model}_{args.features}"
    tag = f"{base_tag}_seed{seed}" if multi else base_tag
    use_ckpt = bool(args.resume or multi)
    if use_ckpt:
        os.makedirs(os.path.join(args.out_dir, "ckpt"), exist_ok=True)
    cfg = _ckpt_config(args, seed)
    if multi:
        print(f"\n========== seed {seed} ==========", flush=True)

    prob_fold = np.zeros((args.folds, len(y)), dtype=np.float32)
    per_fold = []
    for f in range(args.folds):
        v = (f - 1) % args.folds
        split = np.full(len(y), -1, dtype=np.int64)
        split[ok & (fold == f)] = 2
        split[ok & (fold == v)] = 1
        split[ok & (fold != f) & (fold != v)] = 0
        te = split == 2
        npy, js = _ckpt_paths(args, base_tag, seed, f)
        if args.resume and os.path.exists(npy) and os.path.exists(js):
            with open(js) as fh:
                saved = json.load(fh)
            prob = np.load(npy)
            if saved.get("config") == cfg and prob.shape == (len(y),):
                prob_fold[f] = prob
                m = saved["metrics"]
                per_fold.append(m)
                print(f"[seed {seed} fold {f}] resumed from {npy}: MCC {m['MCC']:.3f} AUROC {m['AUROC']:.3f}", flush=True)
                continue
            print(f"[seed {seed} fold {f}] checkpoint {npy} was made with other settings: retraining", flush=True)
        print(f"\n[fold {f}] train {(split == 0).sum():,} val {(split == 1).sum():,} test {(split == 2).sum():,}", flush=True)
        t0 = time.time()
        model, best = train_fold(args.model, xd, eid, y, split, sargs, dev)
        prob = predict_dev(model, xd, eid)
        prob_fold[f] = prob
        m = metrics_at(y[te], prob[te], 0.5)
        if dmask is None:
            m.update({"fold": f, "n_test": int(te.sum()), "best_val_MCC": float(best)})
        else:
            m.update({"fold": f, "n_test": int(te.sum()),
                      ("best_val_decision_AUROC" if args.select_metric == "decision_auroc" else "best_val_MCC"): float(best)})
            td = te & dmask
            md = (metrics_at(y[td], prob[td], 0.5) if len(np.unique(y[td])) == 2
                  else {"MCC": float("nan"), "AUROC": float("nan")})
            m.update({"n_test_D": int(td.sum()), "D_MCC": float(md["MCC"]), "D_AUROC": float(md["AUROC"])})
            print(f"  fold {f} test on D ({int(td.sum()):,} nodes): MCC {md['MCC']:.3f} AUROC {md['AUROC']:.3f}", flush=True)
        per_fold.append(m)
        print(f"  fold {f} test: MCC {m['MCC']:.3f} AUROC {m['AUROC']:.3f} unique R {m['unique_R']:.3f} "
              f"repeat R {m['repeat_R']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if use_ckpt:   # atomic writes: a preempted write never leaves a half file that --resume would trust
            with open(npy + ".tmp", "wb") as fh:
                np.save(fh, prob.astype(np.float32))
            with open(js + ".tmp", "w") as fh:
                json.dump({"config": cfg, "metrics": m}, fh, indent=2, default=float)
            os.replace(npy + ".tmp", npy)
            os.replace(js + ".tmp", js)   # json last: it marks the checkpoint as complete
        if multi:
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    final = prob_fold.mean(axis=0)
    has = fold >= 0
    final[has] = prob_fold[fold[has], np.where(has)[0]]
    pooled = metrics_at(y[ok], final[ok], 0.5)
    mccs = [m["MCC"] for m in per_fold]
    print(f"\nPer-fold test MCC: {np.round(mccs, 3).tolist()}  mean {np.mean(mccs):.3f} +/- {np.std(mccs, ddof=1):.3f}")
    print(f"Pooled held-out MCC {pooled['MCC']:.3f}  AUROC {pooled['AUROC']:.3f}")
    pd.DataFrame({"id": ids, "prob": final, "label": y, "fold": fold, "label_src": labs["label_src"].values}).to_csv(
        os.path.join(args.out_dir, tag + "_preds.csv"), index=False)
    summ = {"graph": graph, "model": args.model, "features": args.features, "seed": seed,
            "per_fold": per_fold, "pooled_heldout": pooled}
    if multi:
        summ.update({"epochs": args.epochs, "patience": args.patience, "deterministic": bool(args.deterministic)})
    if dmask is not None:
        td = ok & dmask
        summ.update({"decision_weight": args.decision_weight, "select_metric": args.select_metric,
                     "decision_min_len": args.decision_min_len, "unitigs": args.unitigs, "n_labelled_D": int(td.sum()),
                     "pooled_heldout_D": metrics_at(y[td], final[td], 0.5)})
    with open(os.path.join(args.out_dir, tag + "_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=2, default=float)
    print(f"Saved {tag}_preds.csv and {tag}_summary.json in {args.out_dir}/")


def set_deterministic():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # must be set before the first cuBLAS call
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    print("deterministic mode: cudnn.deterministic=True, cudnn.benchmark=False, "
          f"use_deterministic_algorithms(True, warn_only=True), CUBLAS_WORKSPACE_CONFIG={os.environ['CUBLAS_WORKSPACE_CONFIG']}",
          flush=True)


def parse_seeds(s):
    try:
        seeds = [int(t) for t in s.replace(" ", "").split(",") if t != ""]
    except ValueError:
        seeds = []
    if not seeds or len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError(f"needs a comma-separated list of distinct ints, got {s!r}")
    return seeds


def main():
    ap = argparse.ArgumentParser(
        description="Genomic-block CV of MLP / GraphSAGE / GCN / GAT node classifiers (GPU if available).",
        epilog="Training recipe: full-batch Adam, up to --epochs 300 with early stopping after --patience 30 epochs "
               "without a better validation MCC (the '300/30' recipe = the defaults). Without --seeds: one run with "
               "--seed and the original output names <graph>_cv_[<model>_]<features>_preds.csv / _summary.json.")
    ap.add_argument("--graph-dir", required=True)
    ap.add_argument("--features", default="base", choices=["all", "base"])
    ap.add_argument("--model", default="sage", choices=["sage", "mlp", "gcn", "gat"])
    ap.add_argument("--fasta", default="")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--block-size", type=int, default=5_000_000)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4, help="GAT attention heads, only used with --model gat (default 4)")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=300, help="max epochs (default 300; the 300/30 recipe)")
    ap.add_argument("--patience", type=int, default=30, help="early-stopping patience on val MCC (default 30; the 300/30 recipe)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the single run (default 0; ignored when --seeds is given)")
    ap.add_argument("--seeds", type=parse_seeds, default=None,
                    help="comma-separated seeds, e.g. 0,1,2,3,4: loop in one process (data loaded once); outputs get a "
                         "_seed<N> suffix (default: single run with --seed and the original file names)")
    ap.add_argument("--deterministic", action="store_true",
                    help="cudnn.deterministic=True, cudnn.benchmark=False, use_deterministic_algorithms(True, "
                         "warn_only=True), CUBLAS_WORKSPACE_CONFIG=:4096:8")
    ap.add_argument("--resume", action="store_true",
                    help="skip a (seed, fold) whose checkpoint <out-dir>/ckpt/<tag>_seed<N>_fold<f>.npy (+ .json) exists "
                         "with the same settings; checkpoints are written whenever --resume or --seeds is given")
    ap.add_argument("--decision-weight", type=float, default=1.0,
                    help="Phase 2 / M2a: multiply the loss weight of training nodes in the walker's decision set D by this "
                         "(default 1 = unchanged; try 3 or 10). Needs --unitigs")
    ap.add_argument("--select-metric", default="mcc", choices=["mcc", "decision_auroc"],
                    help="Phase 2 / M1: early-stopping metric on the val fold: mcc (default) or decision_auroc (AUROC on D). "
                         "decision_auroc needs --unitigs")
    ap.add_argument("--unitigs", default="", help="BCALM unitig FASTA of the graph, for the decision set D (Phase 2 flags only)")
    ap.add_argument("--decision-min-len", type=int, default=64, help="D: minimum unitig length, = walker --min-len (default 64)")
    ap.add_argument("--out-dir", default="cv_results")
    args = ap.parse_args()
    if _phase2(args) and not args.unitigs:
        ap.error("--decision-weight != 1 or --select-metric decision_auroc needs --unitigs (the BCALM FASTA of the graph)")
    os.makedirs(args.out_dir, exist_ok=True)
    if args.deterministic:
        set_deterministic()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "(NO GPU: slow)", flush=True)
    graph = os.path.basename(os.path.normpath(args.graph_dir))

    x, ei, y, _ = load_graph(args.graph_dir)
    if args.features == "all":
        comp = get_composition(args.graph_dir, args.fasta, args.k)
        comp = (comp - comp.mean(0)) / (comp.std(0) + 1e-6)
        x = torch.cat([x, torch.tensor(comp)], dim=1)
    labs = pd.read_csv(os.path.join(args.graph_dir, "nodes_labels.csv"), low_memory=False)
    ids = pd.read_csv(os.path.join(args.graph_dir, "nodes_features.csv"), usecols=["id"])["id"].values
    labs = labs.set_index("id").loc[ids].reset_index()
    pos = labs["ref_pos"].values.astype(np.int64)
    fold = np.where(pos >= 0, (pos // args.block_size) % args.folds, -1)
    ok = ((y == 0) | (y == 1)) & (fold >= 0)
    print(f"Graph: {x.shape[0]:,} nodes; labelled with position: {ok.sum():,} "
          f"(unique {(y[ok] == 0).sum():,}, repeat {(y[ok] == 1).sum():,})", flush=True)
    xd, eid = x.to(dev), ei.to(dev)
    dmask = None
    if _phase2(args):
        try:
            from decision_metrics import decision_mask
        except ImportError:   # repo layout: src/models next to src/eval
            import sys
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "eval"))
            from decision_metrics import decision_mask
        dmask = decision_mask(ids, args.unitigs, args.decision_min_len)
        print(f"decision set D (>= {args.decision_min_len} bp, at a junction; {args.unitigs}): {int(dmask.sum()):,} nodes, "
              f"{int((dmask & ok).sum()):,} of the {int(ok.sum()):,} labelled-with-position nodes; decision weight "
              f"{args.decision_weight:g}, select metric {args.select_metric}; tag suffix {_phase2_suffix(args)}", flush=True)

    multi = args.seeds is not None
    seeds = args.seeds if multi else [args.seed]
    if multi:
        print(f"seeds {seeds}; recipe epochs {args.epochs} / patience {args.patience}; "
              f"deterministic {bool(args.deterministic)}; resume {bool(args.resume)}", flush=True)
    for s in seeds:
        run_seed(args, s, dev, graph, xd, eid, y, ids, labs, fold, ok, multi, dmask)


if __name__ == "__main__":
    main()
