"""missed_repeat_breakdown.py -- M3 diagnostic: WHY are the breakpoints near true repeats still there? (implementation_plan M3, step 1)

Input: the outputs of diagnose_misassemblies.py (best run with --preset quastlike, V5) for one walker assembly:
  <diag>_breakpoints.csv  one row per breakpoint traced to a join (contig, join, a, oa, b, ob, len_a, len_b, cat, fork_degree,
                          dist_bp, near_repeat, near_repeat_missed, ...); cat 'repeat_missed' = a true-repeat unitig >= 64 bp with
                          prob < thr sits AT the join; near_repeat(_missed) = such a unitig within +-window bp of the breakpoint.
plus the same --paths / --unitigs / --preds that diagnose was run with, and optionally nodes_labels.csv (RepeatMasker family).

Every selected breakpoint gets a "culprit": the true-repeat unitig (>= 64 bp, preds label 1) in the window around the join that is
nearest to it (a missed one, prob < --thr, is preferred when there is one). The breakdown is by
  (i)   length class of the join: shortest unitig of the joined pair < --min-len (never scored by the model, never blocked) or >=;
  (ii)  culprit probability band: <0.3, 0.3-0.5, 0.5-0.9, >=0.9; status missed (prob < --thr) or flagged-but-walked (prob >= --thr,
        i.e. not blocked: freed by --decision-only / soft mode / not in the walker's preds);
  (iii) culprit repeat family (RepeatMasker class from nodes_labels.csv rep_family; 'none(<label_src>)' for e.g. multi-hit repeats);
  (iv)  fork degree at the join (max of the out-degree of a's end and the in-degree of b's end: 1, 2, 3+).
For the short joins it also reports whether repeat_aware_walker.py --short-rule R (R = 2, 3, 5) or its degree part would block the
short unitig(s) of the pair, and, as the cost side, the share of ALL short unitigs of the graph each rule would block.
Labels, families and the culprit come from the reference (evaluation only); the --short-rule test uses graph quantities only.

Verdict (printed): which of the three M3 fixes the data point to, by the share of the selected breakpoints in each bucket
  short   : join involves a unitig < --min-len                         -> --short-rule (or train on all lengths with a len<64 feature)
  midprob : culprit missed (prob < --thr) with prob in [0.3, 0.9)      -> thresholding problem, go to M5
  family  : culprit prob < 0.3 and RepeatMasker class LTR/LINE/DNA/Unknown -> family-aware features (homology --ks, copy number)
The buckets can overlap; the largest share wins if it is >= 40% and leads the next by >= 10 points, otherwise the verdict is 'mixed'.

usage: python missed_repeat_breakdown.py --breakpoints diag/predhs_t09_quastlike_breakpoints.csv --paths A/predhs_t09.paths \
         --unitigs work42/reads42.unitigs.fa --preds cv_results_42x70/graph_42x_cvs_base_preds.csv \
         --labels graph_42x_cov70/nodes_labels.csv --thr 0.9 --out m3/predhs_t09
Writes <out>_rows.csv (one row per selected breakpoint) and <out>_breakdown.csv (dimension, group, n, share), prints the verdict.
"""
import argparse, bisect, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repeat_aware_walker import parse, flip

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--breakpoints", required=True, help="<diag>_breakpoints.csv from diagnose_misassemblies.py")
ap.add_argument("--paths", required=True, help="the --paths file diagnose was run with")
ap.add_argument("--unitigs", required=True, help="BCALM unitig FASTA")
ap.add_argument("--preds", required=True, help="id, prob, label (as given to diagnose)")
ap.add_argument("--labels", default="", help="nodes_labels.csv (rep_family, label_src); optional, for the family breakdown")
ap.add_argument("--thr", type=float, default=0.5, help="the walker/annotation threshold: prob < thr = missed")
ap.add_argument("--min-len", type=int, default=64, help="the walker's --min-len (shorter unitigs are never scored or blocked)")
ap.add_argument("--window", type=int, default=150, help="bp on each side of the join searched for the culprit (diagnose's --window)")
ap.add_argument("--k", type=int, default=31)
ap.add_argument("--set", choices=("near", "missed", "all"), default="near",
                help="breakpoints analysed: near (default) = a true repeat within the window (diagnose near_repeat, or cat repeat_*); "
                     "missed = near_repeat_missed or cat repeat_missed only; all = every traced breakpoint")
ap.add_argument("--short-rs", default="2,3,5", help="--short-rule R values whose effect on the short joins is reported")
ap.add_argument("--short-deg", type=int, default=2)
ap.add_argument("--out", required=True)
a = ap.parse_args()
ov = a.k - 1
RS = [float(x) for x in a.short_rs.split(",") if x.strip()]
WEAK = {"LTR", "LINE", "DNA", "Unknown"}

B = pd.read_csv(a.breakpoints) if os.path.getsize(a.breakpoints) > 1 else pd.DataFrame()
if not len(B):
    raise SystemExit(f"no breakpoints in {a.breakpoints}")
for c in ("near_repeat", "near_repeat_missed"):
    B[c] = B[c].astype(str).str.lower().isin(("true", "1"))
cat_rep = B.cat.astype(str).str.startswith("repeat_")
sel = {"near": B.near_repeat | cat_rep, "missed": B.near_repeat_missed | (B.cat == "repeat_missed"),
       "all": pd.Series(True, index=B.index)}[a.set]
print(f"{len(B):,} breakpoints in {a.breakpoints}; cat counts {B.cat.value_counts().to_dict()}")
print(f"selected ({a.set}): {int(sel.sum()):,}  (near a true repeat: {int(B.near_repeat.sum()):,}; near a missed one: "
      f"{int(B.near_repeat_missed.sum()):,}; cat repeat_missed: {int((B.cat == 'repeat_missed').sum()):,})")

seq, km, out = parse(a.unitigs)
ln = {n: len(s) for n, s in seq.items()}
del seq
P = pd.read_csv(a.preds)
prob = dict(zip(P.id.values.tolist(), P.prob.values.tolist()))
lab = dict(zip(P.id.values.tolist(), P.label.values.tolist()))
fam, src = {}, {}
if a.labels:
    Lb = pd.read_csv(a.labels, usecols=lambda c: c in ("id", "rep_family", "label_src"), low_memory=False)
    if "rep_family" in Lb:
        fam = dict(zip(Lb.id.values.tolist(), Lb.rep_family.fillna("").astype(str).tolist()))
    if "label_src" in Lb:
        src = dict(zip(Lb.id.values.tolist(), Lb.label_src.fillna("").astype(str).tolist()))
paths = [[(int(x[:-1]), x[-1]) for x in l.split()] for l in open(a.paths)]


def offsets(path):
    o, off = [], 0
    for n, _ in path:
        o.append(off)
        off += ln[n] - ov
    return o


def short_test(n):
    """(min over neighbours on both ends of km[n]/km[v], or 0 if an end has no neighbour; degree) -- walker --short-rule quantities"""
    nb_p, nb_m = out.get((n, "+"), ()), out.get((n, "-"), ())
    deg = len(nb_p) + len(nb_m)
    if not nb_p or not nb_m:
        return 0.0, deg
    return min(km[n] / max(km[v], 1e-9) for v, _ in list(nb_p) + list(nb_m)), deg


def band(p):
    if not np.isfinite(p): return "no_culprit"
    return "<0.3" if p < 0.3 else "0.3-0.5" if p < 0.5 else "0.5-0.9" if p < 0.9 else ">=0.9"


def fam_class(n):
    if n is None: return "no_culprit"
    if not a.labels: return "n/a(no --labels)"
    f = fam.get(n, "")
    return f.split("/")[0] if f else f"none({src.get(n, '?') or '?'})"


rows = []
for i, r in B[sel].iterrows():
    ci, j = int(r.contig), int(r.join)
    path = paths[ci]; o = offsets(path)
    u, ou, v, ov_ = int(r.a), str(r.oa), int(r.b), str(r.ob)
    c = o[j + 1] + ov / 2                       # the join point (diagnose traced the breakpoint to it, dist_bp away)
    W = a.window + (float(r.dist_bp) if pd.notna(r.get("dist_bp", np.nan)) else 0.0)
    j0 = max(bisect.bisect_right(o, c - W) - 1, 0)
    reps = []
    for jj in range(j0, len(path)):
        if o[jj] > c + W: break
        n = path[jj][0]
        if ln[n] >= 64 and lab.get(n, -1) == 1:
            s, e = o[jj], o[jj] + ln[n]
            reps.append((0.0 if s <= c <= e else min(abs(c - s), abs(c - e)), n))
    miss = [x for x in reps if prob.get(x[1], 0.0) < a.thr]
    cul = min(miss or reps, default=(np.nan, None))
    cn = cul[1]; cp = prob.get(cn, 0.0) if cn is not None else np.nan
    minlen = min(ln[u], ln[v])
    shorts = [n for n in (u, v) if ln[n] < a.min_len]
    st = [short_test(n) for n in shorts]
    row = {"contig": ci, "join": j, "a": u, "b": v, "len_a": ln[u], "len_b": ln[v], "cat": r["cat"], "kind": r.get("kind", ""),
           "join_len_class": f"<{a.min_len}" if minlen < a.min_len else f">={a.min_len}",
           "fork_out_a": len(out.get((u, ou), ())), "fork_in_b": len(out.get((v, flip(ov_)), ())),
           "culprit": cn if cn is not None else -1, "culprit_len": ln[cn] if cn is not None else -1, "culprit_prob": cp,
           "culprit_dist_bp": cul[0], "n_repeats_in_window": len(reps), "n_missed_in_window": len(miss),
           "prob_band": band(cp), "status": ("no_culprit" if cn is None else "missed" if cp < a.thr else "flagged_not_blocked"),
           "family_class": fam_class(cn), "family": fam.get(cn, "") if cn is not None else "",
           "short_min_cov_ratio": max((x[0] for x in st), default=np.nan), "short_max_degree": max((x[1] for x in st), default=-1)}
    row["fork_degree"] = max(row["fork_out_a"], row["fork_in_b"])
    row["fork_class"] = "3+" if row["fork_degree"] >= 3 else str(row["fork_degree"])
    for R in RS:   # would --short-rule R (with --short-deg) block a short unitig of this join?
        row[f"short_rule_R{R:g}"] = bool(shorts) and any(x[0] > R or x[1] > a.short_deg for x in st)
    rows.append(row)
D = pd.DataFrame(rows)
D.to_csv(a.out + "_rows.csv", index=False)
n = len(D)
if not n:
    raise SystemExit("no breakpoints selected")

# ---------- breakdown tables ----------
T = []
def tab(dim, s, sub=None):
    vc = s.value_counts()
    for g, k in vc.items():
        T.append({"dimension": dim, "group": g, "n": int(k), "share": round(k / len(s), 4), "subset": sub or a.set})
tab("join_len_class", D.join_len_class)
tab("prob_band", D.prob_band)
tab("status", D.status)
tab("prob_band_x_status", D.prob_band + " | " + D.status)
tab("family_class", D.family_class)
tab("fork_class", D.fork_class)
tab("join_len_class_x_prob_band", D.join_len_class + " | " + D.prob_band)
tab("family_class_x_prob_band", D.family_class + " | " + D.prob_band)
m = D.status == "missed"
if m.any():
    for dim in ("join_len_class", "prob_band", "family_class", "fork_class"):
        tab(dim, D.loc[m, dim], "missed_only")
sh = D.join_len_class.str.startswith("<")
if sh.any():
    for R in RS:
        tab(f"short_rule_R{R:g}_blocks_a_short_unitig", D.loc[sh, f"short_rule_R{R:g}"].map({True: "yes", False: "no"}), "short_joins")
# cost side: share of ALL short unitigs of the graph each rule would block (false blocks break correct contigs too)
allshort = [x for x, L in ln.items() if L < a.min_len]
if allshort:
    tests = [short_test(x) for x in allshort]
    for R in RS:
        k = sum(1 for cr, dg in tests if cr > R or dg > a.short_deg)
        T.append({"dimension": f"short_rule_R{R:g}_share_of_all_short_unitigs", "group": "blocked", "n": k,
                  "share": round(k / len(allshort), 4), "subset": "graph"})
T = pd.DataFrame(T)
T.to_csv(a.out + "_breakdown.csv", index=False)
pd.set_option("display.width", 200)
for (dim, sub), g in T.groupby(["dimension", "subset"], sort=False):
    print(f"\n[{dim}] ({sub})")
    print(g[["group", "n", "share"]].to_string(index=False))

# ---------- verdict ----------
fix = {"short": float(sh.mean()),
       "midprob": float(((D.culprit_prob >= 0.3) & (D.culprit_prob < 0.9) & (D.status == "missed")).mean()),
       "family": float(((D.culprit_prob < 0.3) & D.family_class.isin(WEAK)).mean())}
hi_rule = float((D.status == "flagged_not_blocked").mean())
order = sorted(fix, key=fix.get, reverse=True)
desc = {"short": "--short-rule in repeat_aware_walker.py (or train on all lengths with a len<64 indicator)",
        "midprob": "thresholding problem: reference-free threshold choice, M5",
        "family": "family-aware features (homology at more --ks, copy number vs chromosome median; weighted multi-class head)"}
print(f"\n===== M3 verdict ({n:,} breakpoints, set {a.set}, thr {a.thr}, window {a.window} bp)")
for k in order:
    print(f"  {k:<8} {100 * fix[k]:5.1f}%  -> {desc[k]}")
print(f"  (culprit prob >= thr yet walked, i.e. freed by a rule/mode, not one of the three fixes: {100 * hi_rule:.1f}% "
      f"[{100 * float((D.prob_band == '>=0.9').mean()):.1f}% with prob >= 0.9]; no culprit in the window: "
      f"{100 * (D.status == 'no_culprit').mean():.1f}%)")
if not a.labels:
    print("  note: no --labels, so the family bucket is 0 by construction")
top, sec = fix[order[0]], fix[order[1]]
if top >= 0.4 and top - sec >= 0.1:
    print(f"VERDICT: {order[0]} dominates -> {desc[order[0]]}")
else:
    print(f"VERDICT: mixed (top {order[0]} {100 * top:.1f}% vs {order[1]} {100 * sec:.1f}%); consider fixing both, {order[0]} first")
print(f"wrote {a.out}_rows.csv, {a.out}_breakdown.csv")
