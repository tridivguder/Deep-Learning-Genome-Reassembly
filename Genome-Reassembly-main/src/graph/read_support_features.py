"""
read_support_features.py -- read support for every join (link) of the unitig graph, reference-free.

For a join a -> b (unitigs overlap by k-1 = 30 bp) the junction (k+1)-mer is the last 31 bases of a plus the first new base
of b. Its count in the reads, c32, says how many reads actually cross this join. De Bruijn graphs built from k-mers
alone can contain joins that no read crosses, and the walker cannot see that. A longer window with up to --ctx bases
of context on both sides (c_ctx, limited by the unitig lengths) additionally says whether reads cross the join WITH
flanking sequence on both sides (the standard way reads resolve repeats shorter than a read).
Works for EVERY join, including those between short unitigs that the node/edge models never see.

Steps: write junction sequences -> ./read_support counts them in the reads (stdin) -> features table.
If --links (links_21x.csv from label_links.py) is given, prints how well each feature separates correct from wrong joins.

Usage (gnn env, ~/work; compile once: gcc -O3 -march=native -o read_support read_support.c):
  zcat reads.fastq.gz | python read_support_features.py --unitigs reads21.unitigs.fa --reads - --links links_21x.csv --out link_support_21x.csv
  (or --reads reads.fastq for a plain file; --reads - reads standard input)
Needs: numpy, pandas, scikit-learn
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repeat_aware_walker import flip, oriented_seq, parse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--unitigs", required=True)
ap.add_argument("--reads", default="-", help="FASTQ/FASTA file, or - for stdin (pipe zcat into this script)")
ap.add_argument("--links", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=31)
ap.add_argument("--binary", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "read_support"))
ap.add_argument("--tmp", default="read_support_tmp")
a = ap.parse_args()
LEVELS = [30, 16, 8, 0]            # context bases on each side; window = 32 + 2*c  (32, 48, 64, 92)
ov = a.k - 1

seq, km, out = parse(a.unitigs)
ln = {n: len(s) for n, s in seq.items()}
canon = []
for (na, oa), nbrs in out.items():
    for nb, ob in nbrs:
        key, rkey = (na, oa, nb, ob), (nb, flip(ob), na, flip(oa))
        if key <= rkey:
            canon.append(key)
print(f"{len(canon):,} distinct links")

os.makedirs(a.tmp, exist_ok=True)
q0, q1, lev = [], [], []
for na, oa, nb, ob in canon:
    sa, sb = oriented_seq(seq, na, oa), oriented_seq(seq, nb, ob)
    q0.append(sa[-(ov + 1):] + sb[ov:ov + 1])
    mx = min(len(sa), len(sb)) - (ov + 1)
    c = next(c for c in LEVELS if c <= mx) if mx >= 0 else 0
    lev.append(c)
    q1.append(sa[-(ov + 1 + c):] + sb[ov:ov + 1 + c])
with open(f"{a.tmp}/q.txt", "w") as f:
    f.write("\n".join(q0 + q1) + "\n")
src = open(a.reads, "rb") if a.reads != "-" else sys.stdin.buffer
subprocess.run([a.binary, "--seqs", f"{a.tmp}/q.txt", "--out", f"{a.tmp}/c.txt"], stdin=src, check=True)
try:   # same array as np.loadtxt(..., dtype=np.int64) (0-d for one line, empty for none), parsed by the faster pandas C engine
    cnt = pd.read_csv(f"{a.tmp}/c.txt", header=None, dtype=np.int64, engine="c").iloc[:, 0].to_numpy()
except pd.errors.EmptyDataError:
    cnt = np.empty(0, dtype=np.int64)
if cnt.size == 1: cnt = cnt.reshape(())
n = len(canon)
c32, cctx = cnt[:n], cnt[n:]
rows = []
for (na, oa, nb, ob), x, y, c in zip(canon, c32, cctx, lev):
    rows.append((na, oa, nb, ob, int(x), int(y), c))
    rows.append((nb, flip(ob), na, flip(oa), int(x), int(y), c))
S = pd.DataFrame(rows, columns=["a", "oa", "b", "ob", "c32", "c_ctx", "ctx_level"])
kmin = np.minimum(S.a.map(km), S.b.map(km)).values + 1e-9
S["support_ratio"] = S.c32 / kmin
S["ctx_ratio"] = S.c_ctx / np.maximum(S.c32, 1)
S.to_csv(a.out, index=False)
print(f"wrote {a.out}")
print(f"links with zero junction support (c32 = 0): {100 * (c32 == 0).mean():.2f}%; "
      f"c32 < 0.1 x min coverage: {100 * (S.support_ratio[::2] < 0.1).mean():.2f}%")

if a.links:
    from sklearn.metrics import average_precision_score, roc_auc_score
    L = pd.read_csv(a.links)
    M = L.merge(S, on=["a", "oa", "b", "ob"], how="left")
    M = M[M.label >= 0]
    print(f"\n{len(M):,} labelled links ({int((M.label == 0).sum()):,} wrong). Separation of wrong joins (higher score = more suspicious):")
    print(f"{'feature':34s} AUROC   AP(wrong)   median correct / wrong")
    for name, v in [("low junction support (-c32)", -M.c32.values.astype(float)),
                    ("low support ratio (-c32/min km)", -M.support_ratio.values),
                    ("low context ratio (-c_ctx/c32)", -M.ctx_ratio.values),
                    ("low context count (-c_ctx)", -M.c_ctx.values.astype(float))]:
        w = (M.label == 0).values
        print(f"{name:34s} {roc_auc_score(w, v):.3f}  {average_precision_score(w, v):.3f}      "
              f"{np.median(np.abs(v[~w])):.2f} / {np.median(np.abs(v[w])):.2f}")
    print("share of wrong joins with c32 = 0: %.1f%%  | of correct: %.1f%%" % (
        100 * (M.c32[M.label == 0] == 0).mean(), 100 * (M.c32[M.label == 1] == 0).mean()))
