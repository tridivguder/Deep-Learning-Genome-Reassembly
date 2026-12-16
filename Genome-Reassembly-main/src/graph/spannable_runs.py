"""Spannability of whole repeat REGIONS: connected runs of flagged unitigs, span = sum(len-30)+30.
usage: python spannable_runs.py --unitigs X.fa --preds preds.csv [--thr 0.5] [--min-len 64]"""
import argparse, sys
import pandas as pd, numpy as np
sys.path.insert(0, ".")
from repeat_aware_walker import parse
ap = argparse.ArgumentParser()
ap.add_argument("--unitigs", required=True); ap.add_argument("--preds", required=True)
ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--min-len", type=int, default=0)
ap.add_argument("--read-len", type=int, default=101)
a = ap.parse_args()
seq, km, out = parse(a.unitigs)
p = pd.read_csv(a.preds)
flag = {int(i) for i in p.loc[p.prob >= a.thr, "id"] if int(i) in seq and len(seq[int(i)]) >= a.min_len}
nb = {n: set() for n in flag}
for (u, _), vs in out.items():
    if u in flag:
        for v, _ in vs:
            if v in flag: nb[u].add(v); nb[v].add(u)
seen, spans, sizes = set(), [], []
for s in flag:
    if s in seen: continue
    st, comp = [s], 0; seen.add(s); tot = 30; n = 0
    while st:
        x = st.pop(); tot += len(seq[x]) - 30; n += 1
        for y in nb[x]:
            if y not in seen: seen.add(y); st.append(y)
    spans.append(tot); sizes.append(n)
sp = np.array(spans)
print(f"flagged runs: {len(sp)} (min-len {a.min_len})")
for lim in (a.read_len - 2, 150, 300, 1000):
    print(f"  region span <= {lim}: {np.mean(sp<=lim)*100:.1f}% of runs; {np.sum(sp[sp<=lim])/np.sum(sp)*100:.1f}% of flagged bases")
print(f"  median span {np.median(sp):.0f}, p90 {np.percentile(sp,90):.0f}, max {sp.max()}")
