"""random_cuts.py -- control cuts for the base-error question (implementation_plan V9).

Learned cuts lower QUAST mismatches per 100 kb (144.4 -> 110-115). Is that learning, or just removing low-support (error-rich) regions?
This writes control cut FASTAs from the same candidates (candidates_scored.csv of a cut_ml.py run, i.e. the same --cand-max) with the
same number of cuts as the learned threshold --match-thr, using cut_ml.py's write_cut logic (pieces named <contig>_p<k>):
  --mode random   choose the cut candidates uniformly at random (--seed)
  --mode distend  rank candidates by dist_end only (default: farthest from a contig end first; ties broken at random with --seed)
The cut count is matched on unique valid cut positions (0 < pos < contig length), which is what cut_ml.py prints as "N cuts".

usage: python random_cuts.py --cand D/candidates_scored.csv --contigs megahit_42x/final.contigs.fa --match-thr 0.5 --mode random --seed 0 --out ctl.fa
"""
import argparse, sys
from collections import defaultdict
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

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--cand", required=True); ap.add_argument("--contigs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--mode", choices=["random", "distend"], required=True)
ap.add_argument("--match-thr", type=float, default=None, help="learned threshold whose cut count is matched (prob >= thr)")
ap.add_argument("--n", type=int, default=None, help="number of cuts (instead of --match-thr)")
ap.add_argument("--cand-max", type=int, default=None, help="optional: only candidates with cmin <= this (default: every candidate of the run, "
                "which already has count <= the run's --cand-max)")
ap.add_argument("--distend-order", choices=["desc", "asc"], default="desc", help="distend mode: desc = farthest from an end first")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
if (a.match_thr is None) == (a.n is None): raise SystemExit("give exactly one of --match-thr or --n")

_fa = _common("fasta")   # same parsing as cut_ml.py (sequences upper-cased, so the output matches its cut FASTAs)
if _fa is not None:
    names, seqs = _fa.read_fasta(a.contigs, upper=True)
else:   # local copy (same output; tests/test_common.py)
    names, seqs, buf, cur = [], [], [], None
    for line in open(a.contigs):
        if line.startswith(">"):
            if cur is not None: seqs.append("".join(buf).upper())
            cur = line; buf = []; names.append(line[1:].split()[0])
        else: buf.append(line.strip())
    seqs.append("".join(buf).upper())
L = np.array([len(s) for s in seqs], np.int64)

C = pd.read_csv(a.cand, float_precision="round_trip")
if a.cand_max is not None: C = C[C.cmin <= a.cand_max]
C = C[(C.pos > 0) & (C.pos < L[C.contig.values])]
# one row per unique (contig, pos) -- the unit write_cut counts; keep the max prob and the dist_end of that position
P = C.groupby(["contig", "pos"], as_index=False).agg(prob=("prob", "max"), dist_end=("dist_end", "first"))
n = int((P.prob >= a.match_thr).sum()) if a.n is None else a.n
if n > len(P): raise SystemExit(f"asked for {n} cuts but only {len(P)} candidate positions")
rng = np.random.default_rng(a.seed)
if a.mode == "random": pick = rng.choice(len(P), size=n, replace=False)
else:
    key = P.dist_end.values.astype(float) * (-1 if a.distend_order == "desc" else 1)
    pick = np.lexsort((rng.random(len(P)), key))[:n]
S = P.iloc[np.sort(pick)]
learned = P.prob >= a.match_thr if a.match_thr is not None else None

def write_cut(path, cutmap):   # identical to cut_ml.py's write_cut
    n = 0
    with open(path, "w") as o:
        for ci, s in enumerate(seqs):
            pts = [0] + sorted(set(p for p in cutmap.get(ci, []) if 0 < p < len(s))) + [len(s)]
            n += len(pts) - 2
            for k in range(len(pts) - 1): o.write(f">{names[ci]}_p{k}\n{s[pts[k]:pts[k + 1]]}\n")
    return n
cm = defaultdict(list)
for ci, p in zip(S.contig, S.pos): cm[int(ci)].append(int(p))
nc = write_cut(a.out, cm)
starts = np.concatenate([[0], np.cumsum(L)])   # contig boundaries; cuts are interior so the pieces are the gaps between all points
pieces = np.diff(np.unique(np.concatenate([starts, starts[S.contig.values] + S.pos.values]))); x = np.sort(pieces[pieces >= 100])[::-1]; cs = np.cumsum(x)
n50 = int(x[np.searchsorted(cs, cs[-1] / 2)]) if len(x) else 0
ov = f"; {int(learned.values[np.sort(pick)].sum()):,} of them are also learned cuts at thr {a.match_thr}" if learned is not None else ""
print(f"{a.mode} (seed {a.seed}): {nc:,} cuts (target {n:,}) from {len(P):,} candidate positions{ov}; N50 of pieces >= 100 bp {n50:,}; wrote {a.out}")
