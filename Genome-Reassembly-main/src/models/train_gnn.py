"""
train_gnn.py

Full-batch node classification (unique vs repeat) on a graph folder produced by
build_graph_and_labels.py. Compares an MLP (no message passing) with GCN,
GraphSAGE and GATv2 using exactly the same inputs, split and loss, so the gap
between the MLP and the GNNs is the contribution of the graph.

Only reference-free features are used (nodes_features.csv). Labels come from
nodes_labels.csv and are used for the loss on train nodes and for evaluation.
Labels never enter the model as inputs. The setting is transductive: the whole
graph is visible during training, but only train-split labels drive the loss.

Usage
  python train_gnn.py --graph-dir graph_21x --model sage
  python train_gnn.py --graph-dir graph_21x --model all

Needs: torch, torch_geometric, pandas, scikit-learn
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (matthews_corrcoef, precision_recall_fscore_support,
                             roc_auc_score)
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv

FEATURES = ["len_log", "kc_log", "cov_log", "gc",
            "deg_left", "deg_right", "deg_total"]


class MLP(nn.Module):
    def __init__(self, d_in, hid, d_out, dropout):
        super().__init__()
        self.l1 = nn.Linear(d_in, hid)
        self.l2 = nn.Linear(hid, hid)
        self.out = nn.Linear(hid, d_out)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(F.relu(self.l1(x)), self.dropout, self.training)
        x = F.dropout(F.relu(self.l2(x)), self.dropout, self.training)
        return self.out(x)


class GNN(nn.Module):
    def __init__(self, kind, d_in, hid, d_out, dropout, heads=4):
        super().__init__()
        self.dropout = dropout
        if kind == "gcn":
            self.c1 = GCNConv(d_in, hid, cached=True)
            self.c2 = GCNConv(hid, hid, cached=True)
        elif kind == "sage":
            self.c1 = SAGEConv(d_in, hid)
            self.c2 = SAGEConv(hid, hid)
        elif kind == "gat":
            self.c1 = GATv2Conv(d_in, hid // heads, heads=heads)
            self.c2 = GATv2Conv(hid, hid // heads, heads=heads)
        else:
            raise ValueError(kind)
        self.out = nn.Linear(hid, d_out)

    def forward(self, x, edge_index):
        x = F.dropout(F.relu(self.c1(x, edge_index)), self.dropout, self.training)
        x = F.dropout(F.relu(self.c2(x, edge_index)), self.dropout, self.training)
        return self.out(x)


def load_graph(graph_dir):
    feats = pd.read_csv(os.path.join(graph_dir, "nodes_features.csv"))
    labs = pd.read_csv(os.path.join(graph_dir, "nodes_labels.csv"), low_memory=False)
    edges = pd.read_csv(os.path.join(graph_dir, "edges.csv"))

    id2i = pd.Series(np.arange(len(feats)), index=feats["id"].values)
    labs = labs.set_index("id").loc[feats["id"].values]
    y = labs["label"].values.astype(np.int64)
    split = labs["split"].values.astype(np.int64)

    x = feats[FEATURES].values.astype(np.float32)
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)  # label-free standardisation

    u = id2i.loc[edges["u"].values].values
    v = id2i.loc[edges["v"].values].values
    ei = np.vstack([np.concatenate([u, v]), np.concatenate([v, u])])
    return (torch.tensor(x), torch.tensor(ei, dtype=torch.long), y, split)


def metrics(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, labels=[0, 1],
                                                 zero_division=0)
    return {"unique_P": p[0], "unique_R": r[0], "unique_F1": f[0],
            "repeat_P": p[1], "repeat_R": r[1], "repeat_F1": f[1],
            "MCC": matthews_corrcoef(y_true, pred),
            "AUROC": roc_auc_score(y_true, prob)}


@torch.no_grad()
def predict(model, x, ei):
    model.eval()
    return torch.softmax(model(x, ei), dim=1)[:, 1].cpu().numpy()


def run(kind, args, x, ei, y, split, dev=None):
    dev = dev if dev is not None else torch.device("cpu")   # x / ei must already be on dev
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ok = (y == 0) | (y == 1)
    tr = np.where(ok & (split == 0))[0]
    va = np.where(ok & (split == 1))[0]
    te = np.where(ok & (split == 2))[0]

    counts = np.bincount(y[tr], minlength=2).astype(np.float32)
    weight = torch.tensor(len(tr) / (2.0 * counts)).to(dev)
    y_t = torch.tensor(y).to(dev)
    tr_t = torch.tensor(tr).to(dev)

    model = (MLP(x.shape[1], args.hidden, 2, args.dropout) if kind == "mlp"
             else GNN(kind, x.shape[1], args.hidden, 2, args.dropout, args.heads)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    best, best_state, bad = -2.0, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(x, ei)
        loss = F.cross_entropy(out[tr_t], y_t[tr_t], weight=weight)
        loss.backward()
        opt.step()

        prob = predict(model, x, ei)
        val_mcc = matthews_corrcoef(y[va], (prob[va] >= 0.5).astype(int))
        if epoch == 1:
            print(f"    first epoch took {time.time() - t0:.1f}s", flush=True)
        if epoch % 5 == 0 or epoch == 1:
            print(f"    epoch {epoch:3d} loss {loss.item():.4f} val MCC {val_mcc:.3f}",
                  flush=True)
        val_cmp = float(np.nan_to_num(val_mcc, nan=-1.0))   # a NaN val MCC never counts as an improvement
        if val_cmp > best:
            best, best_state, bad = val_cmp, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"    early stop at epoch {epoch}", flush=True)
                break

    if best_state is None:   # no epoch ever improved (cannot happen with best = -2 unless training ran 0 epochs): keep the final weights
        print("    WARNING: no best validation state recorded; using the final model state", flush=True)
    else:
        model.load_state_dict(best_state)
    prob = predict(model, x, ei)
    res = {"model": kind, "graph": os.path.basename(os.path.normpath(args.graph_dir)),
           "seed": args.seed, "best_val_MCC": best,
           "val": metrics(y[va], prob[va]), "test": metrics(y[te], prob[te])}
    res["_prob"] = prob
    return res


def show(res):
    for part in ("val", "test"):
        m = res[part]
        print(f"  {part:4s} unique P/R/F1 {m['unique_P']:.3f}/{m['unique_R']:.3f}/"
              f"{m['unique_F1']:.3f} | repeat P/R/F1 {m['repeat_P']:.3f}/"
              f"{m['repeat_R']:.3f}/{m['repeat_F1']:.3f} | MCC {m['MCC']:.3f} | "
              f"AUROC {m['AUROC']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph-dir", required=True)
    ap.add_argument("--model", default="sage",
                    choices=["mlp", "gcn", "sage", "gat", "all"])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4,
                    help="GAT attention heads (hidden must be divisible by heads); "
                         "GAT memory grows with edges x hidden, so use "
                         "--hidden 32 --heads 2 if it gets killed")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="gnn_results")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"],
                    help="where to train (default cpu = the original behaviour); auto = cuda if available")
    ap.add_argument("--save-preds", action="store_true",
                    help="also write <graph>_<model>_seed<N>_testpreds.csv (id, prob, label, fold=4) for the test split, "
                         "for full_metrics.py")
    args = ap.parse_args()

    x, ei, y, split = load_graph(args.graph_dir)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    dev = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    if args.device != "cpu":
        print(f"device: {dev}", flush=True)
    print(f"Graph: {x.shape[0]:,} nodes, {ei.shape[1] // 2:,} undirected edges, "
          f"{x.shape[1]} features")
    os.makedirs(args.out_dir, exist_ok=True)

    kinds = ["mlp", "gcn", "sage", "gat"] if args.model == "all" else [args.model]
    for kind in kinds:
        print(f"\n[{kind}]", flush=True)
        res = run(kind, args, x.to(dev), ei.to(dev), y, split, dev)
        prob = res.pop("_prob")
        show(res)
        if args.save_preds:
            ids = pd.read_csv(os.path.join(args.graph_dir, "nodes_features.csv"), usecols=["id"])["id"].values
            te = np.where(((y == 0) | (y == 1)) & (split == 2))[0]
            pd.DataFrame({"id": ids[te], "prob": prob[te], "label": y[te], "fold": 4}).to_csv(
                os.path.join(args.out_dir, f"{res['graph']}_{kind}_seed{args.seed}_testpreds.csv"), index=False)
        name = f"{res['graph']}_{kind}_seed{args.seed}.json"
        with open(os.path.join(args.out_dir, name), "w") as f:
            json.dump(res, f, indent=2, default=float)


if __name__ == "__main__":
    main()
