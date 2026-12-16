"""choose_threshold.py -- M5 [B4, C3]: choose operating thresholds WITHOUT the reference, from cross-fitted calibration at the training depth.

corrector mode (breakpoint cuts of cut_ml.py):
  1. Out-of-fold (OOF) probabilities at the training depth (e.g. 21x candidates_scored.csv):
       --model indepth : the 'prob' column of the CSV (cut_ml.py's 5-fold grouped CV);
       --model xfer_rel / xfer_raw : the transfer model of cut_ml.py --train-cand (same features, same HGB settings, SEED), whose OOF
                         scores are recomputed here by the same 5-fold grouped CV on the training depth.
  2. Isotonic calibration, cross-fitted as in src/models/calibration.py (fold k calibrated by isotonic regression fitted on the other
     folds' OOF scores; ECE reported), then ONE calibrator fitted on all training OOF scores is frozen (saved with --save JSON).
  3. Rule: t* = the lowest threshold t at which the expected cut precision mean(calibrated p | p >= t) is still >= pi.
     pi: --pi, or from --load JSON (frozen), or chosen once at the training depth = the calibrated expected precision at the
     MCC-optimal OOF threshold there (uses the training labels only; never QUAST), and saved.
  4. Transfer: the frozen calibrator and pi are applied to the TARGET depth's scores (--target-cand: the transfer model, refitted on all
     training candidates as cut_ml.py does, scores the target candidates; or --target-scores xfer_scores.csv from cut_ml.py --save-xfer).
     t* at the target uses only the target's scores: no target label, no reference.
  Cut with:  cut_ml.py ... --train-cand <train csv> --xfer-thrs <t*>   (or --thrs <t*> for the in-depth model).
walker mode (repeat-aware walker node threshold, prob >= thr blocks a node):
  OOF node preds at the training depth (id, prob, label, fold), optional decision-set ids (nodes where a walker decision is made);
  frozen cross-fitted isotonic calibrator; tau* = the lowest threshold whose expected false-block rate among decision-set nodes is
  <= --budget: rate fdr = mean(1 - cal | p >= tau) (unique nodes among blocked nodes), fpr = sum_{p>=tau}(1 - cal) / sum(1 - cal)
  (blocked share of the unique nodes). The budget is given, loaded, or set once at the training depth to the expected rate at the
  walker default --thr 0.5. Applied to the target preds (e.g. cv_results/graph_42x_..._xfer_graph_21x_norm_base_preds.csv, which already
  carries the depth shift), restricted to --target-decision-ids if given.
--quast report.tsv (EVALUATION ONLY, after the fact; it never changes t*): the chosen point's N50 / misassemblies are read from the column
  <--quast-model>_t<t*> if present, else interpolated in threshold between that model's columns (log misassemblies), and compared with
  the best frontier point at the same N50 over --quast-methods (log-linear interpolation in N50 as in frontier_summary.py).
usage:
  python choose_threshold.py --mode corrector --train-cand assembly_break_ml_21x/candidates_scored.csv --model xfer_rel \
      --target-cand assembly_break_ml2/candidates_scored.csv --save thr_corrector_21x.json [--quast q/report.tsv --quast-model xfer_rel]
  python choose_threshold.py --mode corrector --load thr_corrector_21x.json --target-cand assembly_break_ml_7x/candidates_scored.csv
  python choose_threshold.py --mode walker --train-preds cv_results/graph_21x_cv_all_preds.csv --budget 0.05 \
      --target-preds cv_results/graph_42x_xfer_graph_21x_norm_all_preds.csv --save thr_walker_21x.json
"""
import argparse, ast, csv, json, os, re, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import matthews_corrcoef, average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
def load_defs(path, names):
    """the named top-level functions / assignments of a script, without running its argparse code (the scripts are not importable)"""
    tree = ast.parse(open(path, encoding="utf-8").read()); body = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in names: body.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets): body.append(n)
    ns = {"np": np, "re": re}; exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns); return ns
try:
    _cal = load_defs(os.path.join(HERE, "..", "models", "calibration.py"), {"ece"}); ece = _cal["ece"]
except Exception:   # calibration.py not next to this file (e.g. a flat ~/work symlink farm): same definition
    def ece(p, y, bins=10):
        b = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
        for i in range(bins):
            m = b == i
            if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
        return e
try:
    parse_thr = load_defs(os.path.join(HERE, "frontier.py"), {"parse_thr"})["parse_thr"]
except Exception:
    def parse_thr(s):
        if "." in s or len(s) < 2: return float(s)
        return float(s[0] + "." + s[1:])

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--mode", choices=["corrector", "walker"], required=True)
ap.add_argument("--load", default="", help="frozen JSON from an earlier --save (calibrator + pi/budget); training inputs are then not needed")
ap.add_argument("--save", default="", help="write the frozen calibrator + pi/budget + training t* to this JSON")
# corrector
ap.add_argument("--train-cand", default=""); ap.add_argument("--model", choices=["indepth", "xfer_rel", "xfer_raw"], default="xfer_rel")
ap.add_argument("--target-cand", default=""); ap.add_argument("--target-scores", default="", help="xfer_scores.csv of cut_ml.py --save-xfer")
ap.add_argument("--drop-feats", default="", help="as cut_ml.py --drop-feats (must match the cut_ml run that will cut)")
ap.add_argument("--hgb-lr", type=float, default=0.08); ap.add_argument("--hgb-iter", type=int, default=300); ap.add_argument("--cw-cap", type=float, default=20.0)
ap.add_argument("--pi", type=float, default=None, help="expected cut precision target (default: chosen at the training depth, see above)")
# walker
ap.add_argument("--train-preds", default=""); ap.add_argument("--decision-ids", default="", help="file of node ids (one per line, or a CSV with an id column)")
ap.add_argument("--target-preds", default=""); ap.add_argument("--target-decision-ids", default="")
ap.add_argument("--rate", choices=["fdr", "fpr"], default="fdr"); ap.add_argument("--budget", type=float, default=None)
# evaluation only
ap.add_argument("--quast", default="", help="QUAST report.tsv, evaluation only"); ap.add_argument("--quast-model", default="")
ap.add_argument("--quast-methods", default="", help="comma list of frontier methods for the best point (default: all <m>_t<thr> columns)")
a = ap.parse_args()
SEED = int(os.environ.get("SEED", "0"))

def calib_fit(p, y):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
    return {"x": [float(v) for v in iso.X_thresholds_], "y": [float(v) for v in iso.y_thresholds_]}
def calib_apply(c, p): return np.interp(np.asarray(p, float), np.array(c["x"]), np.array(c["y"]))   # == isotonic predict with clip
def cross_fit(p, y, f):
    cal = np.zeros(len(p))
    for k in np.unique(f):
        tr = f != k; cal[f == k] = calib_apply(calib_fit(p[tr], y[tr]), p[f == k])
    return cal

def lowest_threshold(s, c, ok):
    """scores s, calibrated c; ok(cum stats) -> bool, monotone in the threshold. Returns (t*, n flagged, stat) at the LOWEST score value t
    such that ok holds for the set {s >= t} (ties at a value are kept together); (nan, 0, nan) if no t qualifies."""
    o = np.argsort(-s, kind="stable"); ss, cc = s[o], c[o]
    ends = np.r_[np.where(np.diff(ss) != 0)[0], len(ss) - 1] if len(ss) else np.array([], int)
    cs = np.cumsum(cc); n = np.arange(1, len(ss) + 1)
    best = (float("nan"), 0, float("nan"))
    for e in ends:
        st = ok(cs[e], n[e])
        if st is not None: best = (float(ss[e]), int(n[e]), st)
    return best

def read_ids(path):
    if not path: return None
    try:
        d = pd.read_csv(path)
        if "id" in d.columns: return set(d["id"].astype(str))
    except Exception: pass
    return set(l.strip().split(",")[0] for l in open(path) if l.strip() and l.strip().lower() != "id")

def quast_eval(thr):
    """evaluation only: chosen point vs best frontier point at the same N50 in a QUAST report"""
    if not a.quast: return
    r = list(csv.reader(open(a.quast), delimiter="\t")); names = r[0][1:]; rows = {x[0]: dict(zip(names, x[1:])) for x in r[1:]}
    num = lambda v: float(str(v).replace(",", ""))
    by = {}
    for n in names:
        m = re.match(r"(\w+?)_t([\d.]+)$", n)
        if m: by.setdefault(m.group(1), []).append((parse_thr(m.group(2)), num(rows["N50"][n]), num(rows["# misassemblies"][n]), n))
    for k in by: by[k].sort()
    mdl = a.quast_model
    if mdl not in by: print(f"[QUAST, evaluation only] no <{mdl}>_t<thr> columns in {a.quast}; methods there: {sorted(by)}"); return
    pts = by[mdl]; ex = [q for q in pts if abs(q[0] - thr) < 1e-9]
    if ex: n50, mis, how = ex[0][1], ex[0][2], f"column {ex[0][3]}"
    else:
        th = np.array([q[0] for q in pts])
        if not th.min() <= thr <= th.max():
            print(f"[QUAST, evaluation only] t* {thr:.4f} outside the thresholds of {mdl} ({th.min()}..{th.max()}) and no {mdl}_t<t*> column: "
                  f"cut at t* and add it to the QUAST run"); return
        n50 = float(np.interp(thr, th, [q[1] for q in pts])); mis = float(np.exp(np.interp(thr, th, np.log(np.maximum([q[2] for q in pts], 1)))))
        how = "interpolated in threshold between its QUAST columns"
    keep = [m for m in a.quast_methods.split(",") if m] or list(by)
    best, bm = np.inf, ""
    for m in keep:
        if m not in by: continue
        x = np.array([q[1] for q in by[m]]); yv = np.log(np.maximum([q[2] for q in by[m]], 1)); o = np.argsort(x, kind="stable")
        if x.min() <= n50 <= x.max():
            v = float(np.exp(np.interp(n50, x[o], yv[o])))
            if v < best: best, bm = v, m
    print(f"[QUAST, evaluation only -- not used to choose t*] chosen {mdl} at t* {thr:.4f}: N50 {n50:,.0f}, misassemblies {mis:,.1f} ({how})")
    if np.isfinite(best):
        print(f"  best frontier point at N50 {n50:,.0f} over {keep}: {best:,.1f} ({bm}); gap: ratio {mis / max(best, 1):.3f}, "
              f"log10 difference {np.log10(max(mis, 1)) - np.log10(max(best, 1)):+.4f}")
    else: print(f"  no method in {keep} covers N50 {n50:,.0f}")

state = json.load(open(a.load)) if a.load else {}
if state and state.get("mode") != a.mode: raise SystemExit(f"--load {a.load} was saved in mode {state.get('mode')}, not {a.mode}")

# =====================================================================================================================================
if a.mode == "corrector":
    CNT = ["cmin", "cmean", "lmed", "rmed", "flank_min"]
    def rel(D):
        D = D.copy(); den = D.cmed_contig + 1
        for c in CNT: D[c] = D[c] / den
        return D.drop(columns=[c for c in ("cmed_contig", "multi") if c in D.columns])
    def feat_cols(D):
        F = [c for c in D.columns if c not in ("contig", "pos", "group", "label", "prob", "contig_name") and not c.startswith("xfer_")]
        drop = [x.strip() for x in a.drop_feats.split(",") if x.strip()]
        return [c for c in F if c not in drop]
    def hgb(X, y):
        w = np.where(y == 1, min(a.cw_cap, (y == 0).sum() / max((y == 1).sum(), 1)), 1.0)
        return HistGradientBoostingClassifier(max_iter=a.hgb_iter, learning_rate=a.hgb_lr, random_state=SEED).fit(X, y, sample_weight=w)
    model = state.get("model", a.model)
    if not state:
        if not a.train_cand: raise SystemExit("corrector mode needs --train-cand (or --load)")
        T = pd.read_csv(a.train_cand); T = T[T.label >= 0].reset_index(drop=True)
        y, f = T.label.values.astype(int), T.group.values.astype(int)
        if model == "indepth": p = T.prob.values.astype(float)
        else:
            Tt = rel(T) if model == "xfer_rel" else T
            cols = feat_cols(Tt); X = Tt[cols].astype(np.float32); p = np.zeros(len(T))
            for k in sorted(np.unique(f)):
                tr, te = np.where(f != k)[0], np.where(f == k)[0]; p[te] = hgb(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        cf = cross_fit(p, y, f)
        print(f"training depth {a.train_cand} ({model}): {len(T):,} labelled candidates, positives {y.mean() * 100:.1f}%, OOF AP "
              f"{average_precision_score(y, p):.3f} AUROC {roc_auc_score(y, p):.3f}")
        print(f"  calibration (cross-fitted isotonic): ECE raw {ece(p, y):.4f} -> {ece(cf, y):.4f}")
        calib = calib_fit(p, y)
        if a.pi is not None: pi, pi_src = a.pi, "given (--pi)"
        else:   # MCC-optimal OOF threshold at the training depth -> the calibrated expected precision there
            us = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 200)))
            mc = [matthews_corrcoef(y, (p >= t).astype(int)) for t in us]; tm = float(us[int(np.argmax(mc))])
            pi = float(cf[p >= tm].mean()); pi_src = f"chosen at the training depth: expected precision at the MCC-optimal OOF threshold {tm:.4f} (MCC {max(mc):.3f})"
        tt, nt, st = lowest_threshold(p, cf, lambda s, n: s / n if s / n >= pi else None)
        real = y[p >= tt].mean() if nt else float("nan")
        print(f"  pi = {pi:.4f}  [{pi_src}]")
        print(f"  t* at the training depth (cross-fitted calibration): {tt:.6g}: {nt:,} cuts, expected precision {st:.3f}, observed "
              f"(training labels) {real:.3f}")
        state = {"mode": "corrector", "model": model, "train_cand": a.train_cand, "calibrator": calib, "pi": pi, "pi_source": pi_src,
                 "t_star_train": tt, "seed": SEED, "hgb_lr": a.hgb_lr, "hgb_iter": a.hgb_iter, "cw_cap": a.cw_cap, "drop_feats": a.drop_feats}
        if a.save: json.dump(state, open(a.save, "w"), indent=1); print(f"  saved frozen calibrator and pi to {a.save}")
    else:
        if a.pi is not None: state["pi"] = a.pi
        print(f"loaded {a.load}: model {model}, pi {state['pi']:.4f} ({state.get('pi_source', '')}), trained on {state.get('train_cand')}")
        for k in ("hgb_lr", "hgb_iter", "cw_cap", "drop_feats"):
            if k in state: setattr(a, k, state[k])
    pi, calib = state["pi"], state["calibrator"]
    s = None
    if a.target_scores:
        S = pd.read_csv(a.target_scores); col = model if model != "indepth" else "prob"
        if col not in S.columns: raise SystemExit(f"--target-scores has no column {col}")
        s = S[col].values.astype(float); src = f"{a.target_scores}:{col}"
    elif a.target_cand:
        Cc = pd.read_csv(a.target_cand)
        if model == "indepth": s = Cc.prob.values.astype(float); src = f"{a.target_cand}:prob (in-depth)"
        else:
            if not state.get("train_cand") or not os.path.exists(state["train_cand"]): raise SystemExit("the transfer model needs the training candidates (train_cand in the JSON)")
            T = pd.read_csv(state["train_cand"]); T = T[T.label >= 0].reset_index(drop=True)
            Tt, Ct = (rel(T), rel(Cc)) if model == "xfer_rel" else (T, Cc)
            cols = [c for c in feat_cols(Ct) if c in Tt.columns]   # cut_ml.py: target features that the training CSV also has
            s = hgb(Tt[cols].astype(np.float32), T.label.values).predict_proba(Ct[cols].astype(np.float32))[:, 1]
            src = f"{model} model trained on {state['train_cand']}, scoring {a.target_cand}"
    if s is not None:
        c = calib_apply(calib, s)
        t, n, st = lowest_threshold(s, c, lambda sm, k: sm / k if sm / k >= pi else None)
        print(f"\nTARGET ({src}): {len(s):,} candidates; t* = {t!r} -> {n:,} cuts, expected precision {st:.3f} "
              f"(expected true cuts {c[s >= t].sum() if n else 0:,.0f}); no reference used")
        print(f"  cut with: cut_ml.py ... " + (f"--thrs {t!r}" if model == "indepth" else f"--train-cand {state.get('train_cand')} --xfer-thrs {t!r}"))
        quast_eval(t)
    else:
        print("no --target-cand / --target-scores: only the training-depth threshold was computed"); quast_eval(state["t_star_train"])

# =====================================================================================================================================
else:
    def expected_rate(sum_unique_blocked, n_blocked, total_unique):
        return sum_unique_blocked / n_blocked if a.rate == "fdr" else sum_unique_blocked / max(total_unique, 1e-12)
    def choose(s, c, budget):
        u = 1 - c; tot = u.sum(); o = np.argsort(-s, kind="stable"); ss, uu = s[o], u[o]
        ends = np.r_[np.where(np.diff(ss) != 0)[0], len(ss) - 1]; cs = np.cumsum(uu); best = (float("nan"), 0, float("nan"))
        for e in ends:
            r = expected_rate(cs[e], e + 1, tot)
            if r <= budget: best = (float(ss[e]), int(e + 1), float(r))
        return best
    if not state:
        if not a.train_preds: raise SystemExit("walker mode needs --train-preds (or --load)")
        d = pd.read_csv(a.train_preds); d = d[(d.label >= 0) & (d.fold >= 0)].reset_index(drop=True)
        D = read_ids(a.decision_ids)
        p, y, f = d.prob.values.astype(float), d.label.values.astype(int), d.fold.values.astype(int)
        cf = cross_fit(p, y, f); calib = calib_fit(p, y)   # calibrator on all labelled OOF nodes; the rule is evaluated on the decision set
        inD = d.id.astype(str).isin(D).values if D is not None else np.ones(len(d), bool)
        print(f"training depth {a.train_preds}: {len(d):,} labelled OOF nodes (repeat share {y.mean():.3f}); decision set "
              f"{int(inD.sum()):,} nodes" + ("" if D is not None else " (all; no --decision-ids)"))
        print(f"  calibration (cross-fitted isotonic): ECE raw {ece(p, y):.4f} -> {ece(cf, y):.4f}")
        if a.budget is not None: budget, bsrc = a.budget, "given (--budget)"
        else:
            m = inD & (p >= 0.5); u = 1 - cf[inD]
            budget = float((1 - cf[m]).sum() / max(m.sum(), 1)) if a.rate == "fdr" else float((1 - cf[m]).sum() / max(u.sum(), 1e-12))
            bsrc = "chosen at the training depth: the expected rate at the walker default --thr 0.5"
        tt, nt, rt = choose(p[inD], cf[inD], budget)
        m = inD & (p >= tt) if nt else np.zeros(len(p), bool)
        obs = (1 - y[m]).mean() if a.rate == "fdr" else (1 - y[m]).sum() / max((1 - y[inD]).sum(), 1)
        print(f"  budget ({a.rate}) = {budget:.4f}  [{bsrc}]")
        print(f"  tau* at the training depth: {tt:.6g}: {nt:,} blocked decision nodes, expected {a.rate} {rt:.4f}, observed (labels) {obs:.4f}")
        state = {"mode": "walker", "train_preds": a.train_preds, "decision_ids": a.decision_ids, "rate": a.rate, "budget": budget,
                 "budget_source": bsrc, "calibrator": calib, "t_star_train": tt}
        if a.save: json.dump(state, open(a.save, "w"), indent=1); print(f"  saved frozen calibrator and budget to {a.save}")
    else:
        if a.budget is not None: state["budget"] = a.budget
        a.rate = state.get("rate", a.rate)
        print(f"loaded {a.load}: {a.rate} budget {state['budget']:.4f}, trained on {state.get('train_preds')}")
    if a.target_preds:
        P = pd.read_csv(a.target_preds); D2 = read_ids(a.target_decision_ids)
        if D2 is not None: P = P[P.id.astype(str).isin(D2)]
        s = P.prob.values.astype(float); c = calib_apply(state["calibrator"], s)
        t, n, r = choose(s, c, state["budget"])
        print(f"\nTARGET {a.target_preds}: {len(s):,} decision nodes" + ("" if D2 is not None else " (all nodes; no --target-decision-ids)")
              + f"; tau* = {t!r} -> {n:,} blocked, expected {a.rate} {r:.4f}; no reference used")
        print(f"  walk with: repeat_aware_walker.py --mode pred --thr {t!r} ...")
        quast_eval(t)
    else:
        print("no --target-preds: only the training-depth threshold was computed"); quast_eval(state["t_star_train"])
