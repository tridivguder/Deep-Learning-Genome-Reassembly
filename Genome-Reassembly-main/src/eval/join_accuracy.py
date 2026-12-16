"""
join_accuracy.py -- how many of the joins an assembly made are consistent with the reference,
independent of QUAST's ~200 bp threshold.

A join between consecutive unitigs a -> b (oriented) is judged with the unitig-vs-reference PAF:
  correct       some alignment of a and some alignment of b are on the same strand and adjacent on the
                reference (the unitigs overlap by k-1 bases, so the gap is ~ -(k-1), within --tol)
  wrong         both unitigs have good alignments but no pair is adjacent in the right orientation
  unverifiable  a or b has no good alignment (short, unmapped, error)
Report: correct / (correct + wrong) among verifiable joins, plus the share verifiable.

Usage: python join_accuracy.py --paf unitigs_vs_ref.paf --paths a.paths b.paths ... [--k 31 --tol 100]
Paths files come from repeat_aware_walker.py --paths. Needs only the standard library.
"""
import argparse
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--paf", required=True)
ap.add_argument("--paths", nargs="+", required=True)
ap.add_argument("--k", type=int, default=31)
ap.add_argument("--tol", type=int, default=100)
ap.add_argument("--min-cov", type=float, default=0.9)
ap.add_argument("--min-id", type=float, default=0.9)
ap.add_argument("--min-len", type=int, default=64)
a = ap.parse_args()

hits = defaultdict(list)           # id -> [(strand, tstart, tend)]
for line in open(a.paf):
    p = line.split("\t", 12)
    ql = int(p[1])
    if ql < a.min_len:
        continue
    blk = int(p[10])
    if (int(p[3]) - int(p[2])) / ql >= a.min_cov and blk and int(p[9]) / blk >= a.min_id:
        hits[int(p[0])].append((p[4], int(p[7]), int(p[8])))

flip = {"+": "-", "-": "+"}
ov = a.k - 1

def ok(na, oa, nb, ob):
    for sa, s1, e1 in hits[na]:
        ea = sa if oa == "+" else flip[sa]
        for sb, s2, e2 in hits[nb]:
            eb = sb if ob == "+" else flip[sb]
            if ea != eb:
                continue
            if ea == "+" and abs(s2 - (e1 - ov)) <= a.tol:
                return True
            if ea == "-" and abs(e2 - (s1 + ov)) <= a.tol:
                return True
    return False

print("assembly\tjoins\tcorrect\twrong\tunverifiable\taccuracy_%\tverifiable_%\twrong_per_1000_joins")
for pf in a.paths:
    c = w = u = 0
    for line in open(pf):
        t = line.split()
        nodes = [(int(x[:-1]), x[-1]) for x in t]
        for (na, oa), (nb, ob) in zip(nodes, nodes[1:]):
            if not hits.get(na) or not hits.get(nb):
                u += 1
            elif ok(na, oa, nb, ob):
                c += 1
            else:
                w += 1
    n = c + w + u
    acc = 100 * c / (c + w) if c + w else float("nan")
    print(f"{pf.rsplit('/',1)[-1].replace('.paths','')}\t{n}\t{c}\t{w}\t{u}\t{acc:.2f}\t{100*(c+w)/max(n,1):.1f}\t{1000*w/max(n,1):.1f}")
