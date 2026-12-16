"""node_labels_from_links.py -- assembly-aligned node labels from the join labels (reference used for LABELS only).
A unitig is 'problematic' (1) if it is an end of at least one WRONG link (links_*.csv label 0: both unitigs align well, but are not adjacent
in the reference), 'safe' (0) if it has labelled links and all are correct, otherwise unlabelled (-1). Keeps ref_pos / fixed split of the old
labels so the same genomic-block CV applies. Writes <out-dir> with nodes_labels.csv and links to features / edges / unitigs.
usage: python node_labels_from_links.py --graph-dir graph_42x_cov70 --links links_42x.csv --out-dir graph_42x_linklabel"""
import argparse, os
import numpy as np, pandas as pd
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

ap = argparse.ArgumentParser(); ap.add_argument("--graph-dir", required=True); ap.add_argument("--links", required=True)
ap.add_argument("--out-dir", required=True); ap.add_argument("--min-len", type=int, default=64)
a = ap.parse_args()
F = pd.read_csv(os.path.join(a.graph_dir, "nodes_features.csv"))
L = pd.read_csv(os.path.join(a.graph_dir, "nodes_labels.csv"), low_memory=False).set_index("id").loc[F["id"].values].reset_index()
K = pd.read_csv(a.links); K = K[K.label >= 0]
print(f"labelled links: correct {int((K.label == 1).sum()):,}  wrong {int((K.label == 0).sum()):,}")
ids = np.concatenate([K.a.values, K.b.values]); lab = np.concatenate([K.label.values, K.label.values])
g = pd.DataFrame({"id": ids, "wrong": (lab == 0).astype(int), "n": 1}).groupby("id").agg(wrong=("wrong", "sum"), n=("n", "sum"))
m = L[["id"]].merge(g, left_on="id", right_index=True, how="left").fillna(0)
long_ok = (F["length"].values >= a.min_len) if "length" in F else np.ones(len(F), bool)
new = np.full(len(L), -1, np.int64)
new[(m.n.values > 0) & (m.wrong.values == 0)] = 0
new[m.wrong.values > 0] = 1
new[~long_ok | (L.ref_pos.values < 0)] = -1
_bl = _common("blocks")
if _bl is not None:
    split = _bl.fixed_split(L.ref_pos.values, new, 5_000_000)
else:   # local copy (same output; tests/test_common.py)
    blk = (L.ref_pos.values // 5_000_000) % 5
    split = np.where(new >= 0, np.where(blk == 4, 2, np.where(blk == 3, 1, 0)), -1)
src = np.where(new == 1, "wrong_link_end", np.where(new == 0, "all_links_correct", "unlabelled"))
print(f"new labels: problematic {int((new == 1).sum()):,}  safe {int((new == 0).sum()):,}  -> problematic share {np.mean(new[new >= 0] == 1)*100:.1f}%")
old = L.label.values; both = (old >= 0) & (new >= 0)
ct = pd.crosstab(L.label_src.values[both], new[both]); ct.columns = [f"new {'safe' if c == 0 else 'problematic'}" for c in ct.columns]
print("old label (rows) vs new label, nodes labelled in both:"); print(ct)
os.makedirs(a.out_dir, exist_ok=True)
out = L.copy(); out["label"] = new; out["label_src"] = src; out["split"] = split
out.to_csv(os.path.join(a.out_dir, "nodes_labels.csv"), index=False)
for f in ("nodes_features.csv", "edges.csv"):
    d = os.path.join(a.out_dir, f)
    if not os.path.exists(d): os.symlink(os.path.abspath(os.path.join(a.graph_dir, f)), d)
print("wrote", a.out_dir)
