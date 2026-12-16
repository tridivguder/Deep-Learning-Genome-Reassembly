"""
label_links.py -- label every link (join) of the unitig graph as correct / wrong / unverifiable against the
reference, and report how many are usable to train a learned join (edge) model. Reads files only.

Label (same rule as join_accuracy.py): link (a,oa)->(b,ob) is
   1  correct       some alignment of a and of b: same strand, adjacent on the reference (gap ~ -(k-1), +-tol)
   0  wrong         both unitigs align well but no pair of alignments is adjacent
  -1  unverifiable  a or b has no good alignment
Also written per link: out_deg of the source end (fork size), fold = genomic block group of a's first hit
(for block cross-validation), and whether both unitigs have more than one alignment (repeat-like).
The reference only produces LABELS; nothing here is a model input.

Usage: python label_links.py --unitigs reads21.unitigs.fa --paf unitigs21_vs_ref.paf --out links_21x.csv
Needs the standard library only (imports parse from repeat_aware_walker.py; keep it in the same folder).
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repeat_aware_walker import parse, flip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--unitigs", required=True)
ap.add_argument("--paf", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=31)
ap.add_argument("--tol", type=int, default=100)
ap.add_argument("--min-cov", type=float, default=0.9)
ap.add_argument("--min-id", type=float, default=0.9)
ap.add_argument("--min-len", type=int, default=64)
ap.add_argument("--block-size", type=int, default=5_000_000)
a = ap.parse_args()

hits = defaultdict(list)
for line in open(a.paf):
    p = line.split("\t", 12)
    ql = int(p[1])
    if ql < a.min_len:
        continue
    blk = int(p[10])
    if (int(p[3]) - int(p[2])) / ql >= a.min_cov and blk and int(p[9]) / blk >= a.min_id:
        hits[int(p[0])].append((p[4], int(p[7]), int(p[8])))

seq, km, out = parse(a.unitigs)
ov = a.k - 1


def adjacent(na, oa, nb, ob):
    for sa, s1, e1 in hits[na]:
        ea = sa if oa == "+" else flip(sa)
        for sb, s2, e2 in hits[nb]:
            eb = sb if ob == "+" else flip(sb)
            if ea != eb:
                continue
            if ea == "+" and abs(s2 - (e1 - ov)) <= a.tol:
                return True
            if ea == "-" and abs(e2 - (s1 + ov)) <= a.tol:
                return True
    return False


seen, rows, cnt, fork_cnt = set(), [], Counter(), Counter()
for (na, oa), nbrs in out.items():
    for nb, ob in nbrs:
        key = min((na, oa, nb, ob), (nb, flip(ob), na, flip(oa)))
        if key in seen or na == nb:
            continue
        seen.add(key)
        if not hits.get(na) or not hits.get(nb):
            lab = -1
        else:
            lab = 1 if adjacent(na, oa, nb, ob) else 0
        deg = len(nbrs)
        fold = (hits[na][0][1] // a.block_size) % 5 if hits.get(na) else -1
        multi = int(len(hits.get(na, ())) > 1 or len(hits.get(nb, ())) > 1)
        rows.append((na, oa, nb, ob, lab, deg, fold, multi))
        cnt[lab] += 1
        if lab >= 0 and deg > 1:
            fork_cnt[lab] += 1

with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["a", "oa", "b", "ob", "label", "out_deg", "fold", "repeat_like"])
    w.writerows(rows)

tot = sum(cnt.values())
print(f"{tot:,} distinct links")
for lab, name in ((1, "correct"), (0, "wrong"), (-1, "unverifiable")):
    print(f"  {name:13s} {cnt[lab]:>10,}  ({100 * cnt[lab] / tot:.1f}%)")
print(f"labelled links at forks (source end has >1 neighbour): correct {fork_cnt[1]:,}  wrong {fork_cnt[0]:,}")
fc = Counter(r[6] for r in rows if r[4] >= 0)
print("labelled links per genomic fold:", [fc[i] for i in range(5)])
rl = Counter((r[7], r[4]) for r in rows if r[4] >= 0)
print(f"repeat-like (either end >1 alignment): correct {rl[(1, 1)]:,} wrong {rl[(1, 0)]:,}; "
      f"single-copy: correct {rl[(0, 1)]:,} wrong {rl[(0, 0)]:,}")
print("wrote", a.out)
