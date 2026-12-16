"""How many classifier-flagged repeat unitigs could a 101 bp read span (entry base + whole unitig + exit base)?
usage: python spannable.py --unitigs X.unitigs.fa --preds preds.csv [--thr 0.5] [--read-len 101]"""
import argparse, sys
import pandas as pd, numpy as np
sys.path.insert(0, ".")
from repeat_aware_walker import parse, flip

ap = argparse.ArgumentParser()
ap.add_argument("--unitigs", required=True); ap.add_argument("--preds", required=True)
ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--read-len", type=int, default=101)
a = ap.parse_args()
seq, km, out = parse(a.unitigs)
p = pd.read_csv(a.preds)
flag = set(p.loc[p.prob >= a.thr, "id"].astype(int))
true = set(p.loc[p.label == 1, "id"].astype(int)) if "label" in p else set()
def branching(n):
    return any(len(out.get((n, o), ())) > 1 for o in "+-")
rows = []
for n in flag:
    if n in seq:
        rows.append((n, len(seq[n]), branching(n), n in true))
d = pd.DataFrame(rows, columns=["id", "len", "branch", "true"])
lim = a.read_len - 2
print(f"flagged (prob>={a.thr}): {len(d)}; of which branching in the graph: {int(d.branch.sum())}")
for name, s in (("all flagged", d), ("branching flagged", d[d.branch])):
    L = s["len"].values
    print(f"{name}: n={len(s)}  len<={lim}: {np.mean(L<=lim)*100:.1f}%  <=80: {np.mean(L<=80)*100:.1f}%  "
          f"<=60: {np.mean(L<=60)*100:.1f}%  median {np.median(L):.0f}  p90 {np.percentile(L,90):.0f}")
