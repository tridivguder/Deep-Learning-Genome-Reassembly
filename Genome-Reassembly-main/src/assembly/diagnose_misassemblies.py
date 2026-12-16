"""
diagnose_misassemblies.py -- which joins cause the misassemblies that remain?

Independent of QUAST. Contigs are aligned to the reference (minimap2, PAF). A breakpoint is a place where consecutive
alignments of one contig disagree (strand change = inversion, or reference gap differs from contig gap by more than
--mis-size = relocation). Each breakpoint is traced back to the join (consecutive unitig pair in the --paths file) that
sits at that contig position, and the join is annotated:
  short       an unitig < 64 bp is involved (never labelled, model not applied to it)
  repeat_missed   a true-repeat unitig (>= 64 bp) with predicted prob < thr: the classifier missed it
  repeat_flagged  a true-repeat unitig with prob >= thr that was still joined (rules/mode did not block it)
  unique_unique   both unitigs true-unique: a graph/coverage/error problem, not a repeat problem
  unlabelled64    >= 64 bp but no reference label (poorly aligned)
For context the same annotation is computed for ALL joins of the assembly, so enrichment can be judged
(share of breakpoints in a category vs share of all joins in it). Also reports fork degree and coverage ratio.
Counts will not equal QUAST's (different aligner, different thresholds); trends are what matter.

Usage (gnn env, minimap2 on PATH):
  python diagnose_misassemblies.py --contigs X.fa --paths X.paths --unitigs reads21.unitigs.fa \
      --preds cv_results/graph_21x_cv_all_preds.csv --genome genome.fasta --thr 0.5 --out diag_X
Writes diag_X_breakpoints.csv and prints the summary (also diag_X_summary.csv).
--preset quastlike (V5): breakpoints under cut_ml.py's QUAST-like alignment (minimap2 -x asm10 ... -s 65, --min-aln 65 unless
given); the default (asm5, --min-aln 200) is unchanged. Contig names other than contig_<i> (e.g. MEGAHIT k141_N) are mapped
to their record number in --contigs, which must match the line order of --paths.
"""
import argparse, os, subprocess, sys
from collections import Counter, defaultdict
import bisect
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repeat_aware_walker import parse, flip

ap = argparse.ArgumentParser()
ap.add_argument("--contigs", required=True)
ap.add_argument("--paths", required=True)
ap.add_argument("--unitigs", required=True)
ap.add_argument("--preds", required=True, help="id, prob, label (label -1 = unlabelled)")
ap.add_argument("--genome", default="")
ap.add_argument("--paf", default="", help="contigs-vs-genome PAF (made with minimap2 if absent)")
ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--k", type=int, default=31)
ap.add_argument("--mis-size", type=int, default=1000)
ap.add_argument("--min-aln", type=int, default=None, help="min alignment block length (default 200; 65 with --preset quastlike)")
ap.add_argument("--preset", choices=("asm5", "quastlike"), default="asm5",
                help="breakpoint definition: asm5 (default, minimap2 -x asm5, min-aln 200) or quastlike (cut_ml.py's QUAST-like "
                     "minimap2 options asm10 ... -s 65, min-aln 65; default PAF <out>_contigs_quastlike.paf)")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--window", type=int, default=150, help="bp on each side of a breakpoint searched for true-repeat unitigs")
ap.add_argument("--out", required=True)
a = ap.parse_args()
ov = a.k - 1
if a.min_aln is None:
    a.min_aln = 65 if a.preset == "quastlike" else 200
# minimap2 options per preset; quastlike is the exact option string of cut_ml.py (QUAST's own aligner settings)
MM2 = {"asm5": ["-x", "asm5", "--secondary=no"],
       "quastlike": "-x asm10 -B5 -O4,16 --no-long-join -r 200 -s 65 -z 200 --mask-level 0.9 --min-occ 200 -g 2500 --score-N 2 --secondary=no".split()}

# separate default PAF per preset, so a cached asm5 PAF is never reused as the quastlike one
paf = a.paf or a.out + ("_contigs.paf" if a.preset == "asm5" else "_contigs_quastlike.paf")
if a.preset != "asm5":
    print(f"preset {a.preset}: minimap2 {' '.join(MM2[a.preset])}; min-aln {a.min_aln}", flush=True)
if not a.paf:
    if not a.genome:
        raise SystemExit("give --genome (to run minimap2) or --paf")
    if not (os.path.exists(paf) and os.path.getsize(paf) > 0):
        with open(paf, "w") as f:
            subprocess.run(["minimap2"] + MM2[a.preset] + ["-t", str(a.threads), a.genome, a.contigs],
                           stdout=f, stderr=subprocess.DEVNULL, check=True)

seq, km, out = parse(a.unitigs)
P = pd.read_csv(a.preds)
prob = dict(zip(P.id.values.tolist(), P.prob.values.tolist()))
lab = dict(zip(P.id.values.tolist(), P.label.values.tolist()))
paths = [[(int(x[:-1]), x[-1]) for x in l.split()] for l in open(a.paths)]

def annotate(u, ou, v, ov_):
    lu, lv = len(seq[u]), len(seq[v])
    if lu < 64 or lv < 64:
        cat = "short"
    else:
        ls = (lab.get(u, -1), lab.get(v, -1))
        if 1 in ls:
            rid = u if lab.get(u, -1) == 1 else v
            cat = "repeat_missed" if prob.get(rid, 0.0) < a.thr else "repeat_flagged"
        elif ls == (0, 0):
            cat = "unique_unique"
        else:
            cat = "unlabelled64"
    ratio = (km[v] + 1e-9) / (km[u] + 1e-9)
    return cat, len(out.get((u, ou), ())), max(ratio, 1 / ratio)

# --- breakpoints from the contig PAF
al = defaultdict(list)       # contig index -> [(qs, qe, strand, ts, te, block)]
# contig index = line number in --paths = record number in --contigs. Walker names contig_<i> carry it directly (old rule,
# unchanged); any other name (e.g. MEGAHIT k141_123, whose number is NOT the record number) is looked up by FASTA order.
_order = None
def contig_index(name):
    global _order
    if name.startswith("contig_") and name[7:].isdigit():
        return int(name[7:])
    if _order is None:
        _order = {}
        for line in open(a.contigs):
            if line.startswith(">"):
                _order[line[1:].split()[0]] = len(_order)
    return _order[name]
for line in open(paf):
    p = line.split("\t")
    blk = int(p[10])
    if blk < a.min_aln:
        continue
    al[contig_index(p[0])].append((int(p[2]), int(p[3]), p[4], int(p[7]), int(p[8]), blk))
bps = []
for ci, L in al.items():
    L.sort()
    keep = []
    for x in L:      # drop alignments mostly inside the previous one's contig span
        if keep and (min(x[1], keep[-1][1]) - x[0]) > 0.5 * (x[1] - x[0]):
            continue
        keep.append(x)
    for A, B in zip(keep, keep[1:]):
        if A[2] != B[2]:
            kind, inc = "inversion", 0
        else:
            rg = (B[3] - A[4]) if A[2] == "+" else (A[3] - B[4])
            qg = B[0] - A[1]
            inc = rg - qg
            if abs(inc) <= a.mis_size:
                continue
            kind = "relocation"
        bps.append((ci, (A[1] + B[0]) / 2, kind, inc))
print(f"{len(al):,} contigs aligned, {len(bps):,} breakpoints ({Counter(b[2] for b in bps)})")

# --- trace each breakpoint to a join
rows, ambiguous = [], 0
offs_cache = {}
def offsets(ci):
    if ci not in offs_cache:
        o, off = [], 0
        for j, (n, _) in enumerate(paths[ci]):
            o.append(off)
            off += len(seq[n]) - ov
        offs_cache[ci] = o
    return offs_cache[ci]
def near_repeat(ci, q, W):
    """(true repeat >= 64 bp within +-W bp, such a repeat the model missed)"""
    path, o = paths[ci], offsets(ci)
    j0 = max(bisect.bisect_right(o, q - W) - 1, 0)
    rep = miss = False
    for j in range(j0, len(path)):
        if o[j] > q + W:
            break
        n = path[j][0]
        if len(seq[n]) >= 64 and lab.get(n, -1) == 1:
            rep = True
            miss = miss or prob.get(n, 0.0) < a.thr
    return rep, miss
for ci, q, kind, inc in bps:
    path = paths[ci]
    if len(path) < 2:
        continue                       # single-unitig contig: the break is inside the unitig (assembly error elsewhere / misalignment)
    o = offsets(ci)
    d = [abs(q - (o[j + 1] + ov / 2)) for j in range(len(path) - 1)]
    j = int(np.argmin(d))
    if sorted(d)[1:2] and sorted(d)[1] - d[j] < 50:
        ambiguous += 1
    (u, ou), (v, ov_) = path[j], path[j + 1]
    cat, deg, ratio = annotate(u, ou, v, ov_)
    rows.append({"contig": ci, "kind": kind, "inconsistency": inc, "join": j, "a": u, "oa": ou, "b": v, "ob": ov_,
                 "len_a": len(seq[u]), "len_b": len(seq[v]), "cat": cat, "fork_degree": deg, "cov_ratio": round(ratio, 2),
                 "prob_a": prob.get(u, np.nan), "prob_b": prob.get(v, np.nan), "dist_bp": round(d[j]),
                 "near_repeat": near_repeat(ci, q, a.window)[0], "near_repeat_missed": near_repeat(ci, q, a.window)[1]})
B = pd.DataFrame(rows)
B.to_csv(a.out + "_breakpoints.csv", index=False)

# --- all joins for context
allc, allfork = Counter(), Counter()
for path in paths:
    for (u, ou), (v, ov_) in zip(path, path[1:]):
        cat, deg, ratio = annotate(u, ou, v, ov_)
        allc[cat] += 1
        allfork[deg > 1] += 1
tot = sum(allc.values())
bc = B.cat.value_counts() if len(B) else pd.Series(dtype=int)
S = pd.DataFrame({"breakpoints": bc, "all_joins": pd.Series(allc)}).fillna(0).astype(int)
S["%_of_breakpoints"] = (100 * S.breakpoints / max(S.breakpoints.sum(), 1)).round(1)
S["%_of_all_joins"] = (100 * S.all_joins / max(tot, 1)).round(1)
S["enrichment"] = (S["%_of_breakpoints"] / S["%_of_all_joins"].replace(0, np.nan)).round(2)
S["breakpoints_per_10k_joins"] = (1e4 * S.breakpoints / S.all_joins.replace(0, np.nan)).round(1)
S.to_csv(a.out + "_summary.csv")
print(f"\n{len(B):,} breakpoints traced to a join ({ambiguous} ambiguous within 50 bp); {tot:,} joins in the assembly")
print(S.to_string())
if len(B):
    print("\nfork degree at the breakpoint (share): ", (100 * B.fork_degree.clip(upper=3).value_counts(normalize=True).sort_index()).round(1).to_dict(),
          " | all joins at a fork: %.1f%%" % (100 * allfork[True] / tot))
    print("kinds:", B.kind.value_counts().to_dict(), "| median |inconsistency| (relocations): %d" % B[B.kind == "relocation"].inconsistency.abs().median() if (B.kind == "relocation").any() else "")
    print("median unitig length at breakpoint (a, b): %d, %d" % (B.len_a.median(), B.len_b.median()))

if len(B):
    # base rate: the same window test at random joins of the assembly
    rng = np.random.default_rng(0)
    flat = [(ci, j) for ci, p in enumerate(paths) for j in range(len(p) - 1)]
    pick = rng.choice(len(flat), size=min(100000, len(flat)), replace=False)
    base = []
    for i in pick:
        ci, j = flat[i]
        base.append(near_repeat(ci, offsets(ci)[j + 1] + ov / 2, a.window))
    base = np.array(base)
    print(f"\nwindow +-{a.window} bp: true repeat (>= 64 bp) near the breakpoint: {100 * B.near_repeat.mean():.1f}% "
          f"(random joins: {100 * base[:, 0].mean():.1f}%); of those, missed by the model (prob < {a.thr}): "
          f"{int(B.near_repeat_missed.sum())} breakpoints (random joins: {100 * base[:, 1].mean():.1f}%)")
    print(f"breakpoints with NO true repeat nearby: {int((~B.near_repeat).sum())}")
