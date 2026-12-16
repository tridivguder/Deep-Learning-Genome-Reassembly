"""cut_proxy.py -- cheap frontier evaluator for cut_ml.py runs, from candidates_scored.csv + the cached PAF (implementation_plan E2).

For each threshold t the cut positions are exactly those cut_ml.py's write_cut uses (candidates with prob >= t, unique per contig,
0 < pos < contig length). Then:
  proxy misassemblies = true breakpoints (same derivation as cut_ml.py: minimap2 blocks >= --min-aln, overlap filter, strand change or
                        |ref gap - contig gap| > --mis-size) that have NO cut in the same contig within --tol bp,
  proxy N50           = N50 of the resulting pieces >= --min-contig bp (QUAST --min-contig 100).
This is a proxy, not QUAST: QUAST realigns the pieces and can count differently where cuts land between alignment blocks. Use --quast to
compare it with QUAST at the thresholds QUAST was run at (R^2 of misassemblies, N50 relative error), and --pool to pool such comparisons.
Runs in seconds (no FASTA is written).

usage: python cut_proxy.py --cand D/candidates_scored.csv --paf D/contigs_vs_ref_quastlike.paf --contigs megahit_42x/final.contigs.fa
                           [--thrs 0.1,0.15,...] [--quast D/quast/report.tsv --quast-model mlcut] --out D/proxy.csv
       python cut_proxy.py --pool a/proxy.csv b/proxy.csv ...     (pooled proxy-vs-QUAST R^2 over every row that has QUAST values)
"""
import argparse, csv, os, re, sys
from collections import defaultdict
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--cand"); ap.add_argument("--paf"); ap.add_argument("--contigs")
ap.add_argument("--thrs", default="", help="comma list; default 0.1,0.15,...,0.9")
ap.add_argument("--tol", type=int, default=100); ap.add_argument("--mis-size", type=int, default=1000); ap.add_argument("--min-aln", type=int, default=65)
ap.add_argument("--min-contig", type=int, default=100)
ap.add_argument("--prob-col", default="prob", help="score column of the candidates file (default prob)")
ap.add_argument("--quast", action="append", default=[], help="QUAST report.tsv with columns <model>_t<thr> (repeatable)")
ap.add_argument("--quast-model", default="mlcut", help="model tag of the QUAST columns that belong to this run (default mlcut)")
ap.add_argument("--label", default="", help="free text copied into the 'run' column (e.g. seed2)")
ap.add_argument("--out", default="")
ap.add_argument("--pool", nargs="*", default=None, help="pool proxy CSVs written by this script and print proxy-vs-QUAST agreement")
a = ap.parse_args()

def r2(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0: return float("nan")
    return float(np.corrcoef(x, y)[0, 1] ** 2)
def agreement(D, what):
    D = D[D.quast_mis.notna()]
    if not len(D): print(f"{what}: no thresholds with QUAST values"); return
    rel = (D.proxy_N50 - D.quast_N50) / D.quast_N50
    print(f"{what}: {len(D)} points; misassemblies R^2 {r2(D.proxy_mis, D.quast_mis):.4f}, mean proxy/QUAST ratio "
          f"{(D.proxy_mis / D.quast_mis.clip(lower=1)).mean():.3f}; N50 relative error mean {rel.mean() * 100:+.2f}%, "
          f"max |err| {rel.abs().max() * 100:.2f}% (plan target: R^2 > 0.95, N50 within 1%)")

if a.pool is not None:
    D = pd.concat([pd.read_csv(p) for p in a.pool], ignore_index=True); agreement(D, f"pooled over {len(a.pool)} files"); sys.exit()
for k in ("cand", "paf", "contigs"):
    if not getattr(a, k): raise SystemExit(f"--{k} is required (unless --pool)")

# ---------- contigs (names/lengths in cut_ml.py's order, so candidate 'contig' indices match) ----------
names, lens, n = [], [], None
for line in open(a.contigs):
    if line.startswith(">"):
        if n is not None: lens.append(n)
        names.append(line[1:].split()[0]); n = 0
    else: n += len(line.strip())
if n is not None: lens.append(n)
lens = np.array(lens, np.int64); idx_of = {nm: i for i, nm in enumerate(names)}
starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64); total = int(lens.sum())

# ---------- true breakpoints, same logic as cut_ml.py ----------
al = defaultdict(list)
for line in open(a.paf):
    p = line.split("\t")
    if int(p[10]) >= a.min_aln: al[idx_of[p[0]]].append((int(p[2]), int(p[3]), p[4], int(p[7]), int(p[8]), int(p[10])))
bps = defaultdict(list)
for ci, Ls in al.items():
    Ls.sort(); keep = []
    for x in Ls:
        if keep and (min(x[1], keep[-1][1]) - x[0]) > 0.5 * (x[1] - x[0]): continue
        keep.append(x)
    for A, B in zip(keep, keep[1:]):
        if A[2] != B[2]: bps[ci].append(int((A[1] + B[0]) / 2))
        else:
            rg = (B[3] - A[4]) if A[2] == "+" else (A[3] - B[4]); qg = B[0] - A[1]
            if abs(rg - qg) > a.mis_size: bps[ci].append(int((A[1] + B[0]) / 2))
bc = np.array([ci for ci, v in bps.items() for _ in v], np.int64); bp = np.array([b for v in bps.values() for b in v], np.int64)
nb = len(bp)
print(f"{len(names):,} contigs, {len(al):,} aligned; {nb:,} true breakpoints", file=sys.stderr)

C = pd.read_csv(a.cand, float_precision="round_trip")
cc, cp, pr = C.contig.values.astype(np.int64), C.pos.values.astype(np.int64), C[a.prob_col].values.astype(float)
valid = (cp > 0) & (cp < lens[cc])

def n50(pieces):
    x = np.sort(pieces[pieces >= a.min_contig])[::-1]
    if not len(x): return 0
    cs = np.cumsum(x); return int(x[np.searchsorted(cs, cs[-1] / 2)])
def evaluate(sel_contig, sel_pos):
    """cuts (contig, pos) -> (n_cuts, proxy misassemblies, N50 of pieces >= min-contig, n pieces >= min-contig)"""
    g = np.unique(starts[sel_contig] + sel_pos)                 # unique per contig = write_cut's set(); interior so never a boundary
    gc = np.searchsorted(starts, g, side="right") - 1           # contig of each cut
    pieces = np.diff(np.unique(np.concatenate([starts, [total], g])))
    if nb:
        B = starts[bc] + bp; i = np.searchsorted(g, B); fixed = np.zeros(nb, bool)
        for j in (i - 1, i):
            ok = (j >= 0) & (j < len(g)); jj = np.clip(j, 0, max(len(g) - 1, 0))
            if len(g): fixed |= ok & (gc[jj] == bc) & (np.abs(g[jj] - B) <= a.tol)
        mis = int((~fixed).sum())
    else: mis = 0
    return len(g), mis, n50(pieces), int((pieces >= a.min_contig).sum())

thrs = [float(x) for x in a.thrs.split(",") if x.strip()] if a.thrs else [round(0.1 + 0.05 * k, 2) for k in range(17)]
def parse_thr(s):   # as frontier_summary.py
    if "." in s or len(s) < 2: return float(s)
    return float(s[0] + "." + s[1:])
quast = {}
for rp in a.quast:
    r = list(csv.reader(open(rp), delimiter="\t")); qn = r[0][1:]; rows = {x[0]: dict(zip(qn, x[1:])) for x in r[1:]}
    for col in qn:
        m = re.match(r"(\w+?)_t([\d.]+)$", col)
        if m and m.group(1) == a.quast_model:
            quast[round(parse_thr(m.group(2)), 6)] = (float(rows["# misassemblies"][col].replace(",", "")), float(rows["N50"][col].replace(",", "")))
for t in quast:
    if all(abs(t - x) > 1e-9 for x in thrs): thrs.append(t)
thrs = sorted(set(thrs))

out = []
nc0, m0, n0, k0 = evaluate(np.zeros(0, np.int64), np.zeros(0, np.int64))
oracle = evaluate(bc[(bp > 0) & (bp < lens[bc])], bp[(bp > 0) & (bp < lens[bc])])
print(f"no cuts: proxy misassemblies {m0:,}, N50 {n0:,}; oracle (cut at every true breakpoint): {oracle[0]:,} cuts, N50 {oracle[2]:,}")
print("thr    cuts   proxy_mis  proxy_N50  pieces" + ("   quast_mis  quast_N50" if quast else ""))
for t in thrs:
    s = valid & (pr >= t); ncut, mis, nn, npc = evaluate(cc[s], cp[s])
    q = quast.get(round(t, 6), (np.nan, np.nan))
    out.append({"run": a.label, "thr": t, "n_cuts": ncut, "proxy_mis": mis, "proxy_N50": nn, "pieces": npc, "quast_mis": q[0], "quast_N50": q[1]})
    print(f"{t:<5} {ncut:>7,} {mis:>10,} {nn:>10,} {npc:>8,}" + (f" {q[0]:>10,.0f} {q[1]:>10,.0f}" if quast and np.isfinite(q[0]) else ""))
D = pd.DataFrame(out)
if quast: agreement(D, "proxy vs QUAST")
if a.out:
    D.to_csv(a.out, index=False); print(f"wrote {a.out}")
