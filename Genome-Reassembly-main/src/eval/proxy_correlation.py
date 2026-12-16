"""
proxy_correlation.py -- do QUAST-free proxies rank the walker assemblies the way QUAST misassemblies do? (M1 check, Phase 2)

Inputs (all from existing tools; nothing here needs QUAST except the report being checked against):
  --report     QUAST report.tsv of the frontier run (columns <model>_t<thr>, e.g. assembly_42x_frontier/quast/report.tsv).
               Tags are parsed exactly as frontier_summary.py does (regex (\\w+?)_t([\\d.]+)$ and parse_thr: t05 -> 0.5).
  --join       join_accuracy.py output(s) (its stdout, tab-separated: assembly joins correct wrong unverifiable accuracy_%
               verifiable_% wrong_per_1000_joins), one row per walker run; the assembly column is the .paths file name,
               so it must be <model>_t<thr> like the QUAST columns. Several files may be given; header lines are skipped.
  --decision   decision_metrics.py CSV(s); its `name` column must equal the model names of the report (sage, gbm, ...).
  --asm-dir    folder with the walker FASTAs <model>_t<thr>.fa. Used for the assembly length behind "wrong joins per Mb"
               and for the proxy's own N50 (contigs >= --min-contig, the QUAST convention), so the join proxy is fully
               QUAST-free. Without it the QUAST "Total length" and N50 rows are used.

Proxies (all oriented as "badness": larger = worse, so a usable proxy has a POSITIVE Spearman rho with misassemblies)
  point-level (one value per (model, thr)):
    join_wrong_per_Mb    wrong joins / assembly Mb       (the plan's join-level proxy)
    join_wrong_per_1000  wrong joins per 1000 joins      (join_accuracy.py's own column)
    join_err_pct         100 - accuracy_% among verifiable joins
    negMCC_D / negMCC_all   -MCC at prob >= thr on D / on all labelled nodes (needs that thr in decision_metrics --thr)
  model-level (one value per model):
    negAUROC_D, negAP_D, negAUROC_all, negAP_all, negAUROC_long   (-AUROC / -AP from decision_metrics.py)

Correlations (Spearman rho of proxy vs QUAST # misassemblies)
  A  matched threshold : across models at each threshold (n = number of models), then the mean over thresholds
  B  all points        : over every (model, thr) point
  C  matched N50       : misassemblies interpolated at each --grid N50 (log-linear within each model's range, as
                         frontier_summary.py) vs the model-level proxy, and vs the point proxy interpolated at the same
                         N50 on its own N50 axis; per grid point across models, mean over grid points, and pooled.
Verdict: a proxy is "usable" if rho > --usable (default 0.8) on C (the matched-N50 comparison, which is what model
selection needs), i.e. the mean over grid points of the rho across models; A, B and the pooled C (which also
rewards the common trend of proxy and misassemblies with N50) are printed for context. With 4 models, rho across models moves in steps of 0.2,
so rho > 0.8 there means a perfect ranking: read A/C per grid point with that in mind.

Outputs (prefix --out): <out>_points.csv (every (model, thr) with QUAST and proxy values), <out>_rho.csv (every rho),
<out>_verdict.txt (the printed verdict).

Usage
  python proxy_correlation.py --report assembly_42x_frontier/quast/report.tsv --join phase2_selection/join_accuracy.tsv \
         --decision phase2_selection/decision_metrics_42x.csv --asm-dir phase2_selection/asm --out phase2_selection/proxy
Needs: numpy, pandas, scipy
"""
import argparse
import csv
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TAG = re.compile(r"(\w+?)_t([\d.]+)$")   # frontier_summary.py's column regex


def parse_thr(s):
    """threshold tag -> float; copied from frontier_summary.py (a script with top-level code, so it cannot be imported).
    With a dot it is taken literally (0.5 -> 0.5); without one a decimal point goes after the first digit (05 -> 0.5)."""
    if "." in s or len(s) < 2: return float(s)
    return float(s[0] + "." + s[1:])


def num(s):
    return float(str(s).replace(",", ""))


def read_report(path):
    r = list(csv.reader(open(path), delimiter="\t"))
    names = r[0][1:]
    rows = {x[0]: dict(zip(names, x[1:])) for x in r[1:]}
    out = []
    for n in names:
        m = TAG.match(n)
        if not m:
            continue
        rec = {"model": m.group(1), "thr": parse_thr(m.group(2)), "tag": n,
               "N50": num(rows["N50"][n]), "misassemblies": num(rows["# misassemblies"][n])}
        if "Total length" in rows:
            rec["quast_total_len"] = num(rows["Total length"][n])
        out.append(rec)
    return pd.DataFrame(out)


def read_join(paths):
    recs = []
    for p in paths:
        for line in open(p):
            t = line.rstrip("\n").split("\t")
            if len(t) < 8 or t[0] == "assembly":
                continue
            m = TAG.match(t[0])
            if not m:
                print(f"join: skipped row {t[0]!r} (not <model>_t<thr>)", file=sys.stderr)
                continue
            recs.append({"model": m.group(1), "thr": parse_thr(m.group(2)), "joins": int(t[1]), "correct": int(t[2]),
                         "wrong": int(t[3]), "unverifiable": int(t[4]), "accuracy_pct": float(t[5]),
                         "join_wrong_per_1000": float(t[7])})
    return pd.DataFrame(recs)


def fasta_stats(path, min_contig):
    lens, cur = [], 0
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if cur: lens.append(cur)
                cur = 0
            else:
                cur += len(line.strip())
    if cur: lens.append(cur)
    l = np.sort(np.array([x for x in lens if x >= min_contig], dtype=np.int64))[::-1]
    if not len(l):
        return 0, 0
    return int(l.sum()), int(l[np.searchsorted(np.cumsum(l), l.sum() / 2)])


def rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    k = np.isfinite(x) & np.isfinite(y)
    if k.sum() < 3 or np.unique(x[k]).size < 2 or np.unique(y[k]).size < 2:
        return float("nan"), int(k.sum())
    return float(spearmanr(x[k], y[k]).correlation), int(k.sum())


def interp_at(n50, val, g, log=False):
    """value at N50 g from one model's points (sorted by N50); None outside the range (as frontier_summary.py)."""
    o = np.argsort(n50)
    x, v = np.asarray(n50, float)[o], np.asarray(val, float)[o]
    k = np.isfinite(v)
    x, v = x[k], v[k]
    if len(x) < 1 or not (x.min() <= g <= x.max()):
        return None
    if log:
        return float(np.exp(np.interp(g, x, np.log(np.maximum(v, 1)))))
    return float(np.interp(g, x, v))


def make_grid(spec, pts):
    if spec.strip().lower() == "auto":   # same rule as frontier_summary.py --grid auto
        by = pts.groupby("model").N50
        lo, hi = by.min().max(), by.max().min()
        if not lo < hi:
            raise SystemExit(f"--grid auto: the models' N50 ranges do not overlap ({lo:.0f}..{hi:.0f}); pass --grid explicitly")
        g = sorted(set(int(round(v)) for v in np.geomspace(lo, hi, 8)))
        return [min(max(v, int(np.ceil(lo))), int(np.floor(hi))) for v in g]
    if spec.strip():
        return [float(x) for x in spec.split(",") if x.strip()]
    return [1000, 1100, 1200, 1300, 1400, 1500]


def main():
    ap = argparse.ArgumentParser(description="Spearman correlation of QUAST-free proxies with QUAST misassemblies.")
    ap.add_argument("--report", required=True, help="QUAST report.tsv with <model>_t<thr> columns")
    ap.add_argument("--join", nargs="*", default=[], help="join_accuracy.py output file(s)")
    ap.add_argument("--decision", nargs="*", default=[], help="decision_metrics.py CSV(s)")
    ap.add_argument("--asm-dir", default="", help="folder with <model>_t<thr>.fa walker outputs (length, proxy N50)")
    ap.add_argument("--min-contig", type=int, default=100, help="QUAST --min-contig convention for length / N50 (default 100)")
    ap.add_argument("--grid", default="", help="matched-N50 grid: comma list or 'auto' (as frontier_summary.py; default 1000..1500)")
    ap.add_argument("--usable", type=float, default=0.8, help="rho threshold for 'usable' (default 0.8)")
    ap.add_argument("--models", nargs="*", default=None, help="only these models (default: all in the report)")
    ap.add_argument("--out", required=True, help="output prefix")
    args = ap.parse_args()

    pts = read_report(args.report)
    if args.models:
        pts = pts[pts.model.isin(args.models)]
    if pts.empty:
        raise SystemExit("no <model>_t<thr> columns in the report")
    pts = pts.sort_values(["model", "thr"]).reset_index(drop=True)
    models = list(dict.fromkeys(pts.model))

    # assembly length and proxy N50 (QUAST-free when --asm-dir is given)
    tot, pn50 = [], []
    for _, r in pts.iterrows():
        fa = os.path.join(args.asm_dir, r.tag + ".fa") if args.asm_dir else ""
        if fa and os.path.exists(fa):
            t, n = fasta_stats(fa, args.min_contig)
        else:
            if args.asm_dir:
                print(f"note: {fa} missing, using QUAST length / N50 for {r.tag}", file=sys.stderr)
            t, n = r.get("quast_total_len", float("nan")), r.N50
        tot.append(t); pn50.append(n)
    pts["asm_len"], pts["proxy_N50"] = tot, pn50

    point_proxies, model_proxies = [], []
    if args.join:
        J = read_join(args.join).drop_duplicates(["model", "thr"], keep="last")
        pts = pts.merge(J, on=["model", "thr"], how="left")
        pts["join_wrong_per_Mb"] = pts.wrong / (pts.asm_len / 1e6)
        pts["join_err_pct"] = 100 - pts.accuracy_pct
        point_proxies += ["join_wrong_per_Mb", "join_wrong_per_1000", "join_err_pct"]
        miss = pts.wrong.isna().sum()
        if miss:
            print(f"note: {miss} report points have no join_accuracy row", file=sys.stderr)
    if args.decision:
        Dm = pd.concat([pd.read_csv(p) for p in args.decision], ignore_index=True).drop_duplicates(
            ["name", "subset", "thr"], keep="last")
        for sub in ("D", "all"):
            s = Dm[Dm.subset == sub][["name", "thr", "MCC"]].rename(columns={"name": "model", "MCC": f"negMCC_{sub}"})
            s[f"negMCC_{sub}"] = -s[f"negMCC_{sub}"]
            s["thr"] = s.thr.round(6)
            pts["thr_r"] = pts.thr.round(6)
            pts = pts.merge(s.rename(columns={"thr": "thr_r"}), on=["model", "thr_r"], how="left").drop(columns="thr_r")
            if pts[f"negMCC_{sub}"].notna().any():
                point_proxies.append(f"negMCC_{sub}")
        lvl = Dm.drop_duplicates(["name", "subset"])
        for sub, met in (("D", "AUROC"), ("D", "AP"), ("all", "AUROC"), ("all", "AP"), ("long", "AUROC")):
            col = f"neg{met}_{sub}"
            m = {r["name"]: -r[met] for _, r in lvl[lvl.subset == sub].iterrows()}
            pts[col] = pts.model.map(m)
            if pts[col].notna().any():
                model_proxies.append(col)
        share = {r["name"]: r.share_of_labelled for _, r in lvl[lvl.subset == "D"].iterrows()}
        pts["D_share"] = pts.model.map(share)
    if not point_proxies and not model_proxies:
        raise SystemExit("give --join and/or --decision")

    grid = make_grid(args.grid, pts)
    rows = []

    def add(proxy, kind, scope, r_, n):
        rows.append({"proxy": proxy, "comparison": kind, "scope": scope, "rho": r_, "n": n})

    for p in point_proxies + model_proxies:
        # A: across models at matched threshold
        for t, g in pts.groupby("thr"):
            add(p, "A_matched_thr", f"thr={t:g}", *rho(g[p], g.misassemblies))
        # B: all points
        add(p, "B_all_points", "all", *rho(pts[p], pts.misassemblies))
    # C: matched N50
    mis_at = {m: {g: interp_at(d.N50.values, d.misassemblies.values, g, log=True) for g in grid}
              for m, d in pts.groupby("model")}
    pooled = {p: ([], []) for p in point_proxies}
    for g in grid:
        ms = [m for m in models if mis_at[m][g] is not None]
        y = [mis_at[m][g] for m in ms]
        for p in model_proxies:
            x = [pts.loc[pts.model == m, p].iloc[0] for m in ms]
            add(p, "C_matched_N50", f"N50={g:g}", *rho(x, y))
        for p in point_proxies:
            x = []
            for m in ms:
                d = pts[pts.model == m]
                v = interp_at(d.proxy_N50.values, d[p].values, g)
                x.append(np.nan if v is None else v)
            add(p, "C_matched_N50", f"N50={g:g}", *rho(x, y))
            pooled[p][0].extend(x); pooled[p][1].extend(y)
    for p in point_proxies:
        add(p, "C_matched_N50", "pooled", *rho(*pooled[p]))
    R = pd.DataFrame(rows)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pts.to_csv(args.out + "_points.csv", index=False)
    R.to_csv(args.out + "_rho.csv", index=False)

    lines = [f"report {args.report}: models {models}, {len(pts)} points; N50 grid {grid}",
             f"Spearman rho of proxy (badness: larger = worse) vs QUAST misassemblies; usable if rho > {args.usable} on C",
             "", f"{'proxy':<22} {'A thr (mean)':>13} {'B all pts':>10} {'C N50 (mean)':>13} {'C pooled':>9}  verdict"]
    for p in point_proxies + model_proxies:
        a = R[(R.proxy == p) & (R.comparison == "A_matched_thr")].rho
        b = R[(R.proxy == p) & (R.comparison == "B_all_points")].rho
        c = R[(R.proxy == p) & (R.comparison == "C_matched_N50") & (R.scope != "pooled")].rho
        cp = R[(R.proxy == p) & (R.comparison == "C_matched_N50") & (R.scope == "pooled")].rho
        am, bm, cm = a.mean(), b.mean() if len(b) else np.nan, c.mean()
        cpm = cp.mean() if len(cp) else np.nan
        key = cm
        verdict = "n/a (too few points)" if not np.isfinite(key) else ("USABLE" if key > args.usable else "not usable")
        lines.append(f"{p:<22} {am:>13.3f} {bm:>10.3f} {cm:>13.3f} {cpm:>9.3f}  {verdict}")
    lines += ["", "Verdict = mean over grid points of the rho across models at matched N50 (the model-selection question). "
              "'C pooled' (point proxies only) pools all (model, N50) pairs and is inflated by the common trend with N50; context only.",
              f"With {len(models)} models, a per-threshold / per-N50 rho across models moves in steps of "
              f"{12 / max(len(models) * (len(models) ** 2 - 1), 1):.3g}" + (" (rho > 0.8 = a perfect ranking)." if len(models) == 4 else ".")]
    txt = "\n".join(lines)
    print(txt)
    with open(args.out + "_verdict.txt", "w") as fh:
        fh.write(txt + "\n")
    print(f"\nwrote {args.out}_points.csv, {args.out}_rho.csv, {args.out}_verdict.txt")


if __name__ == "__main__":
    main()
