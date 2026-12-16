"""cut_ml.py -- learn WHICH low-read-support points of an assembly are real misjoins (and cut only those).
Candidates: runs of consecutive windows with read count <= --cand-max (from contig_window_support.py).  Features are reference-free
(support profile, flank coverage, position in contig, repeat-likeness of the two flanks measured by k-mer sharing across the contig set, GC).
Labels: a candidate is positive if a TRUE breakpoint (contig aligned to the reference with minimap2 asm5: strand change or reference/contig gap
mismatch > 1 kb) lies within --tol bp. The reference only makes labels and the evaluation. 5-fold CV by genomic block of the contig.
Writes candidates + out-of-fold probabilities, cut FASTAs for several thresholds, and an oracle (cut exactly at the true breakpoints).
usage: python cut_ml.py --contigs megahit_42x/final.contigs.fa --windows windows_mh_w64.csv --genome genome.fasta --out-dir assembly_break_ml"""
import argparse, json, os, re, subprocess, sys
from collections import defaultdict
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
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

ap = argparse.ArgumentParser()
ap.add_argument("--contigs", required=True); ap.add_argument("--windows", required=True); ap.add_argument("--genome", default="")
ap.add_argument("--paf", default=""); ap.add_argument("--out-dir", required=True)
ap.add_argument("--w", type=int, default=64); ap.add_argument("--cand-max", type=int, default=3); ap.add_argument("--tol", type=int, default=100)
ap.add_argument("--mis-size", type=int, default=1000); ap.add_argument("--min-aln", type=int, default=65)
ap.add_argument("--train-cand", default="", help="candidates_scored.csv from another run (e.g. 42x): train on it, score THIS assembly (transfer test)")
ap.add_argument("--flank", type=int, default=60); ap.add_argument("--kk", type=int, default=21)
ap.add_argument("--thrs", default="0.02,0.05,0.1,0.2,0.3,0.5,0.7"); ap.add_argument("--block-size", type=int, default=5_000_000)
ap.add_argument("--trust-paf", action="store_true", help="reuse an existing PAF even if its <paf>.meta sidecar does not match --contigs")
ap.add_argument("--block-offset", type=int, default=0, help="shift (bp) of the CV block grid: group = ((ref_pos + offset) // block_size) %% 5. "
                "Default 0 = the original grouping; other offsets give a second variance source for the corrector (V2)")
ap.add_argument("--no-fasta", action="store_true", help="do not write any cut FASTA (cut counts are still printed); candidates_scored.csv is "
                "written as usual. For fast sweeps with src/eval/cut_proxy.py (E2)")
ap.add_argument("--drop-feats", default="", help="comma list of feature names removed from the model's feature list (FEAT), e.g. 'multi' for "
                "contigs without a multi= tag. The columns stay in candidates_scored.csv. Default: none (all features)")
ap.add_argument("--extra-feats", default="", help="CSV of extra per-candidate feature columns keyed by (contig, pos) = the candidate key of "
                "candidates_scored.csv (contig = record index in --contigs), e.g. from flank_repeat_prob.py. Merged before CV; candidates "
                "missing from it get NaN. A 'contig_name' column is ignored. Default: none")
ap.add_argument("--hgb-lr", type=float, default=0.08, help="HistGradientBoosting learning_rate (CV and transfer models; default 0.08)")
ap.add_argument("--hgb-iter", type=int, default=300, help="HistGradientBoosting max_iter (CV and transfer models; default 300)")
ap.add_argument("--cw-cap", type=float, default=20.0, help="cap of the positive-class weight (negatives/positives, capped; default 20)")
ap.add_argument("--xfer-thrs", default="0.3,0.5,0.7", help="thresholds of the --train-cand transfer cut FASTAs (default 0.3,0.5,0.7), e.g. "
                "a t* from src/eval/choose_threshold.py")
ap.add_argument("--save-xfer", action="store_true", help="with --train-cand: also write xfer_scores.csv (contig, pos, label, xfer_raw, xfer_rel)")
a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
SEED = int(os.environ.get("SEED", "0"))   # random_state of the classifiers; default 0 = the original hard-coded value (cut_ml_seed.py is a shim to this)

_fa, _bl = _common("fasta"), _common("blocks")
if _fa is not None:
    names, seqs, _hdrs = _fa.read_fasta(a.contigs, upper=True, headers=True)
    multi = [float(m.group(1)) if m else 1.0 for m in (re.search(r"multi=([\d.]+)", h) for h in _hdrs)]; del _hdrs
    idx_of = {n: i for i, n in enumerate(names)}
else:   # local copy (same output; tests/test_common.py)
    names, seqs, multi, buf, cur = [], [], [], [], None
    for line in open(a.contigs):
        if line.startswith(">"):
            if cur is not None: seqs.append("".join(buf).upper())
            cur = line; buf = []; names.append(line[1:].split()[0])
            m = re.search(r"multi=([\d.]+)", line); multi.append(float(m.group(1)) if m else 1.0)
        else: buf.append(line.strip())
    seqs.append("".join(buf).upper()); idx_of = {n: i for i, n in enumerate(names)}
print(f"{len(seqs):,} contigs")

# ---------- truth: breakpoints from alignment ----------
paf = a.paf or os.path.join(a.out_dir, "contigs_vs_ref_quastlike.paf")
# sidecar <paf>.meta records which contig file the PAF was made from, so a cached PAF from another assembly is not silently reused
def contig_meta():
    st = os.stat(a.contigs)
    return {"contigs": os.path.realpath(a.contigs), "size": int(st.st_size), "mtime": int(st.st_mtime), "n_contigs": len(seqs)}
meta_path = paf + ".meta"
if not (os.path.exists(paf) and os.path.getsize(paf) > 0):
    # QUAST's own aligner settings (minimap2 -x asm10 ... -s 65), so the truth matches what QUAST counts; primary chains only
    opts = "-x asm10 -B5 -O4,16 --no-long-join -r 200 -s 65 -z 200 --mask-level 0.9 --min-occ 200 -g 2500 --score-N 2 --secondary=no".split()
    with open(paf, "w") as f:
        subprocess.run(["minimap2"] + opts + ["-t", "8", a.genome, a.contigs], stdout=f, stderr=subprocess.DEVNULL, check=True)
    with open(meta_path, "w") as f: json.dump(contig_meta(), f, indent=1)
elif os.path.exists(meta_path):
    meta_old, meta_now = json.load(open(meta_path)), contig_meta()
    # only content-level fields are checked (path/mtime change on a plain copy of the same contigs; they are kept in the meta for information)
    diff = [k for k in ("size", "n_contigs") if meta_old.get(k) != meta_now[k]]
    if diff:
        msg = (f"cached PAF {paf} does not match --contigs {a.contigs} (per {meta_path}); differing: "
               + "; ".join(f"{k}: meta {meta_old.get(k)!r} vs now {meta_now[k]!r}" for k in diff))
        if not a.trust_paf:
            raise SystemExit("ERROR: " + msg + "\nDelete the PAF (and its .meta) to realign, or pass --trust-paf to reuse it anyway.")
        print("WARNING (--trust-paf): " + msg, file=sys.stderr, flush=True)
else:
    print(f"WARNING: reusing existing PAF {paf} without a {os.path.basename(meta_path)} sidecar; cannot check that it was made from "
          f"{a.contigs}. Labels are wrong if it belongs to another assembly.", file=sys.stderr, flush=True)
al = defaultdict(list)
for line in open(paf):
    p = line.split("\t")
    if int(p[10]) >= a.min_aln: al[idx_of[p[0]]].append((int(p[2]), int(p[3]), p[4], int(p[7]), int(p[8]), int(p[10])))
bps = defaultdict(list); group = np.full(len(seqs), -1)
for ci, Ls in al.items():
    Ls.sort(); keep = []
    for x in Ls:
        if keep and (min(x[1], keep[-1][1]) - x[0]) > 0.5 * (x[1] - x[0]): continue
        keep.append(x)
    best = max(Ls, key=lambda x: x[5])
    group[ci] = (_bl.block_group(best[3], a.block_size, offset=a.block_offset) if _bl is not None
                 else ((best[3] + a.block_offset) // a.block_size) % 5)
    for A, B in zip(keep, keep[1:]):
        if A[2] != B[2]: bps[ci].append(int((A[1] + B[0]) / 2))
        else:
            rg = (B[3] - A[4]) if A[2] == "+" else (A[3] - B[4]); qg = B[0] - A[1]
            if abs(rg - qg) > a.mis_size: bps[ci].append(int((A[1] + B[0]) / 2))
nb = sum(len(v) for v in bps.values())
print(f"{len(al):,} contigs aligned; {nb:,} true breakpoints in {len(bps):,} contigs")

# ---------- repeat-likeness: 21-mer multiplicity over the whole contig set ----------
LUT = np.full(256, 4, np.uint8)
for i, ch in enumerate("ACGT"): LUT[ord(ch)] = i
K = a.kk
def canon(M):
    f = np.zeros(M.shape, np.uint64); r = np.zeros(M.shape, np.uint64)
    return f, r
allcodes = LUT[np.frombuffer("".join(seqs).encode(), np.uint8)]
n_nonacgt = int((allcodes == 4).sum())
print(f"WARNING: {n_nonacgt:,} non-ACGT bases in the contigs; they are counted as T in the background {K}-mer multiplicities "
      f"(flank features themselves skip non-ACGT flanks)" if n_nonacgt else f"note: contigs contain no non-ACGT bases", file=sys.stderr, flush=True)
allcodes = np.minimum(allcodes, 3).astype(np.uint8)
lens = np.array([len(s) for s in seqs]); starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
N = len(allcodes) - K + 1
# memory (E4): window i is kept iff it lies fully inside one contig (the old rule pos_in + K <= Lof), built as one bool array without
# the int32 repeat arrays; canonical k-mers are built in chunks with in-place ops into one preallocated array, sorted in place, and
# counted from the sorted array (np.unique would sort a second copy). Same uk / uc values and dtypes as before.
_nok = np.maximum(lens - K + 1, 0)
_ok = np.repeat(np.tile(np.array([True, False]), len(lens)), np.column_stack([_nok, lens - _nok]).ravel())[:N]
CHUNK = 1 << 22
can = np.empty(int(_ok.sum()), np.uint64); _o = 0
for _s in range(0, N, CHUNK):
    _e = min(N, _s + CHUNK); _m = _e - _s
    fwd = np.zeros(_m, np.uint64); rc = np.zeros(_m, np.uint64); c = np.empty(_m, np.uint64)
    for j in range(K):
        np.copyto(c, allcodes[_s + j:_e + j]); fwd <<= np.uint64(2); fwd |= c
        np.subtract(np.uint64(3), c, out=c); c <<= np.uint64(2 * j); rc |= c
    np.minimum(fwd, rc, out=fwd); del rc, c
    _v = fwd[_ok[_s:_e]]; can[_o:_o + len(_v)] = _v; _o += len(_v); del fwd, _v
del _ok, _nok
can.sort()
if len(can):
    _new = np.empty(len(can), bool); _new[0] = True; np.not_equal(can[1:], can[:-1], out=_new[1:])
    uk = can[_new]; uc = np.diff(np.append(np.flatnonzero(_new), len(can))); del _new
else:
    uk, uc = np.unique(can, return_counts=True)
del can
print(f"{len(uk):,} distinct {K}-mers; {np.mean(uc >= 2) * 100:.1f}% occur in >= 2 places", flush=True)
def flank_feats(strs):
    """mean log multiplicity, share of k-mers with multiplicity >= 2, GC, per flank string (None -> nan)"""
    out = np.full((len(strs), 3), np.nan)
    ok = [i for i, s in enumerate(strs) if s is not None and len(s) >= K + 5 and set(s) <= set("ACGT")]
    if not ok: return out
    Ls = np.array([len(strs[i]) for i in ok])
    for L in np.unique(Ls):
        sel = [i for i, l in zip(ok, Ls) if l == L]
        M = np.minimum(LUT[np.frombuffer("".join(strs[i] for i in sel).encode(), np.uint8)], 3).reshape(len(sel), L)
        n = L - K + 1; f = np.zeros((len(sel), n), np.uint64); r = np.zeros((len(sel), n), np.uint64)
        for j in range(K):
            c = M[:, j:j + n].astype(np.uint64); f = (f << np.uint64(2)) | c; r |= (np.uint64(3) - c) << np.uint64(2 * j)
        q = np.minimum(f, r); ix = np.searchsorted(uk, q.ravel()); cnt = uc[ix].reshape(q.shape)
        out[sel, 0] = np.log(cnt).mean(1); out[sel, 1] = (cnt >= 2).mean(1)
        out[sel, 2] = ((M == 1) | (M == 2)).mean(1)
    return out

# ---------- candidates ----------
W = pd.read_csv(a.windows); rows = []
for ci, g in W.groupby("contig"):
    g = g.sort_values("start"); st = g.start.values; ct = g["count"].values; low = ct <= a.cand_max; n = len(ct)
    i = 0
    while i < n:
        if low[i]:
            j = i
            while j + 1 < n and low[j + 1]: j += 1
            lo, hi = st[j], st[i] + a.w; pos = int((lo + hi) // 2) if hi > lo else int(lo)
            Lf = ct[max(0, i - 6):i]; Rf = ct[j + 1:j + 7]; run = ct[i:j + 1]
            rows.append((ci, pos, j - i + 1, run.min(), run.mean(), int((run == 0).sum()), int((run <= 1).sum()),
                         np.median(Lf) if len(Lf) else np.nan, np.median(Rf) if len(Rf) else np.nan, np.median(ct), len(seqs[ci]), multi[ci]))
            i = j + 1
        else: i += 1
C = pd.DataFrame(rows, columns=["contig", "pos", "nwin", "cmin", "cmean", "nzero", "nle1", "lmed", "rmed", "cmed_contig", "length", "multi"])
C["dist_end"] = np.minimum(C.pos, C.length - C.pos); C["flank_min"] = np.fmin(C.lmed, C.rmed); C["flank_ratio"] = C.cmin / (C.flank_min + 1)
C["flank_asym"] = np.abs(C.lmed - C.rmed) / (C.lmed + C.rmed + 1); C["rel_to_contig"] = C.flank_min / (C.cmed_contig + 1)
FL = a.flank
ls = [seqs[c][max(0, p - FL):p] if p >= K + 5 else None for c, p in zip(C.contig, C.pos)]
rs = [seqs[c][p:p + FL] if len(seqs[c]) - p >= K + 5 else None for c, p in zip(C.contig, C.pos)]
FLf, FRf = flank_feats(ls), flank_feats(rs)
for k, nm in enumerate(["rep", "rep2", "gc"]):
    C[f"L_{nm}"] = FLf[:, k]; C[f"R_{nm}"] = FRf[:, k]
C["rep_max"] = np.fmax(C.L_rep, C.R_rep); C["rep_diff"] = np.abs(C.L_rep - C.R_rep); C["rep_min"] = np.fmin(C.L_rep, C.R_rep)
C["group"] = group[C.contig.values]
# label = a true breakpoint within tol of the candidate; cap = true breakpoints with a candidate within tol. Per-contig searchsorted
# (same result as the original O(breakpoints x candidates) any(abs(p - b) <= tol) loops).
def _near(q, ref, tol):
    """for each value in q: is some value of the sorted array ref within tol?"""
    if len(ref) == 0: return np.zeros(len(q), bool)
    i = np.searchsorted(ref, q); lo = ref[np.clip(i - 1, 0, len(ref) - 1)]; hi = ref[np.clip(i, 0, len(ref) - 1)]
    return (np.abs(q - lo) <= tol) | (np.abs(q - hi) <= tol)
lab = np.zeros(len(C), int); cap = 0
_cc = C.contig.values; _pp = C.pos.values.astype(np.int64); _ord = np.lexsort((_pp, _cc))
_uc, _first = np.unique(_cc[_ord], return_index=True); _end = np.append(_first[1:], len(_ord)); _sl = dict(zip(_uc.tolist(), zip(_first, _end)))
for ci, bl in bps.items():
    if not bl or ci not in _sl: continue
    s0, s1 = _sl[ci]; rows_ci = _ord[s0:s1]; p_ci = _pp[rows_ci]; b_ci = np.asarray(bl, np.int64)
    lab[rows_ci[_near(p_ci, np.sort(b_ci), a.tol)]] = 1
    cap += int(_near(b_ci, p_ci, a.tol).sum())
C["label"] = np.where(C.group >= 0, lab, -1)
print(f"{len(C):,} candidates (count <= {a.cand_max}); positives {int((C.label == 1).sum()):,}; true breakpoints covered by a candidate: {cap:,} of {nb:,} ({cap / max(nb, 1) * 100:.1f}%)")

# ---------- optional extra features (--extra-feats), keyed by the candidate (contig, pos) ----------
if a.extra_feats:
    E = pd.read_csv(a.extra_feats)
    if not {"contig", "pos"} <= set(E.columns): raise SystemExit(f"--extra-feats {a.extra_feats}: needs columns contig, pos")
    E = E.drop(columns=[c for c in ("contig_name",) if c in E.columns])
    newc = [c for c in E.columns if c not in ("contig", "pos")]
    clash = [c for c in newc if c in C.columns]
    if clash: raise SystemExit(f"--extra-feats: columns already exist among the candidate columns: {clash}")
    if E.duplicated(["contig", "pos"]).any(): raise SystemExit("--extra-feats: duplicated (contig, pos) keys")
    E = E.astype({"contig": C.contig.dtype, "pos": C.pos.dtype})
    n0 = len(C); C = C.merge(E, on=["contig", "pos"], how="left", validate="m:1")
    assert len(C) == n0
    nmatch = int(C[newc].notna().any(axis=1).sum())
    print(f"--extra-feats: {len(newc)} columns {newc} from {a.extra_feats}; {nmatch:,} of {n0:,} candidates have a value", flush=True)

# ---------- grouped CV ----------
FEAT = [c for c in C.columns if c not in ("contig", "pos", "group", "label")]
if a.drop_feats:
    _drop = [x.strip() for x in a.drop_feats.split(",") if x.strip()]
    _unk = [x for x in _drop if x not in FEAT]
    if _unk: raise SystemExit(f"--drop-feats: unknown feature(s) {_unk}; features are {FEAT}")
    FEAT = [c for c in FEAT if c not in _drop]
    print(f"--drop-feats: model uses {len(FEAT)} features (dropped {_drop})", flush=True)
X = C[FEAT].astype(np.float32); y = C.label.values; g = C.group.values; ok = y >= 0
prob = np.zeros(len(C)); fold_models = []
for f in range(5):
    tr = np.where(ok & (g != f))[0]; te = np.where(ok & (g == f))[0]
    wt = np.where(y[tr] == 1, min(a.cw_cap, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)), 1.0)
    m = HistGradientBoostingClassifier(max_iter=a.hgb_iter, learning_rate=a.hgb_lr, random_state=SEED).fit(X.iloc[tr], y[tr], sample_weight=wt)
    fold_models.append(m); prob[te] = m.predict_proba(X.iloc[te])[:, 1]
    print(f"fold {f}: n {len(te):,}  positives {int(y[te].sum())}  AUROC {roc_auc_score(y[te], prob[te]):.3f}  AP {average_precision_score(y[te], prob[te]):.3f}", flush=True)
for f_, m in enumerate(fold_models): pass
un = ~ok
if un.any(): prob[un] = np.mean([m.predict_proba(X.iloc[un])[:, 1] for m in fold_models], axis=0)
C["prob"] = prob
print(f"pooled: AUROC {roc_auc_score(y[ok], prob[ok]):.3f}  AP {average_precision_score(y[ok], prob[ok]):.3f}  (positive rate {y[ok].mean() * 100:.1f}%)")
for t in (0.05, 0.1, 0.2, 0.3, 0.5):
    s = ok & (prob >= t); tp = int((y[s] == 1).sum())
    print(f"  prob >= {t}: {int(s.sum()):,} cuts, precision {tp / max(s.sum(), 1):.3f}, recall of candidate positives {tp / max(int((y[ok] == 1).sum()), 1):.3f}")
C.to_csv(os.path.join(a.out_dir, "candidates_scored.csv"), index=False)

# ---------- write cut FASTAs ----------
def write_cut(path, cutmap):
    n = 0
    if a.no_fasta:   # --no-fasta: count the cuts exactly as below, write nothing
        for ci, s in enumerate(seqs): n += len(set(p for p in cutmap.get(ci, []) if 0 < p < len(s)))
        return n
    with open(path, "w") as o:
        for ci, s in enumerate(seqs):
            pts = [0] + sorted(set(p for p in cutmap.get(ci, []) if 0 < p < len(s))) + [len(s)]
            n += len(pts) - 2
            for k in range(len(pts) - 1): o.write(f">{names[ci]}_p{k}\n{s[pts[k]:pts[k + 1]]}\n")
    return n
for t in [float(x) for x in a.thrs.split(",")]:
    cm = defaultdict(list)
    for ci, p, pr in zip(C.contig, C.pos, C.prob):
        if pr >= t: cm[ci].append(int(p))
    print(f"threshold {t}: {write_cut(os.path.join(a.out_dir, f'mlcut_t{t}.fa'), cm):,} cuts")
print(f"oracle: {write_cut(os.path.join(a.out_dir, 'oracle_cut.fa'), {ci: list(v) for ci, v in bps.items()}):,} cuts at the true breakpoints")

# ---------- transfer: model trained on another depth/assembly ----------
if a.train_cand:
    T = pd.read_csv(a.train_cand); T = T[T.label >= 0].reset_index(drop=True)
    CNT = ["cmin", "cmean", "lmed", "rmed", "flank_min"]
    def rel(D):
        D = D.copy(); den = D.cmed_contig + 1
        for c in CNT: D[c] = D[c] / den
        return D.drop(columns=[c for c in ("cmed_contig", "multi") if c in D.columns])
    XS = C[["contig", "pos", "label"]].copy()
    for tag, (Tt, Cc) in {"xfer_raw": (T, C), "xfer_rel": (rel(T), rel(C))}.items():
        cols = [c for c in FEAT if c in Tt.columns]
        wt = np.where(Tt.label.values == 1, min(a.cw_cap, (Tt.label == 0).sum() / max((Tt.label == 1).sum(), 1)), 1.0)
        m = HistGradientBoostingClassifier(max_iter=a.hgb_iter, learning_rate=a.hgb_lr, random_state=SEED).fit(Tt[cols].astype(np.float32), Tt.label.values, sample_weight=wt)
        pr = m.predict_proba(Cc[cols].astype(np.float32))[:, 1]; okk = C.label.values >= 0; XS[tag] = pr
        print(f"{tag}: trained on {len(Tt):,} candidates ({a.train_cand}); on this assembly AUROC {roc_auc_score(C.label.values[okk], pr[okk]):.3f}  AP {average_precision_score(C.label.values[okk], pr[okk]):.3f}")
        for t in [float(x) for x in a.xfer_thrs.split(",")]:
            cm = defaultdict(list)
            for ci, p, q in zip(C.contig, C.pos, pr):
                if q >= t: cm[ci].append(int(p))
            print(f"  {tag} threshold {t}: {write_cut(os.path.join(a.out_dir, f'{tag}_t{t}.fa'), cm):,} cuts")
    if a.save_xfer:
        XS.to_csv(os.path.join(a.out_dir, "xfer_scores.csv"), index=False); print(f"wrote {os.path.join(a.out_dir, 'xfer_scores.csv')}")
