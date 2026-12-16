"""xfer_cut.py -- transfer test without recomputing features: train the breakpoint classifier on one assembly's candidates_scored.csv
(e.g. 42x) and cut ANOTHER assembly (e.g. 21x) with it. Two variants: raw counts and depth-normalised counts.
usage: python xfer_cut.py --contigs megahit_21x/final.contigs.fa --cand assembly_break_ml_21x/candidates_scored.csv \
         --train-cand assembly_break_ml2/candidates_scored.csv --out-dir assembly_break_ml_21x"""
import argparse, os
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
ap = argparse.ArgumentParser(); ap.add_argument("--contigs", required=True); ap.add_argument("--cand", required=True)
ap.add_argument("--train-cand", required=True); ap.add_argument("--out-dir", required=True); ap.add_argument("--thrs", default="0.3,0.5,0.7")
a = ap.parse_args()
SEED = int(os.environ.get("SEED", "0"))   # classifier random_state; default 0 = the original hard-coded value
_fa = _common("fasta")
if _fa is not None:
    names, seqs = _fa.read_fasta(a.contigs)
else:   # local copy (same output; tests/test_common.py)
    names, seqs, buf, cur = [], [], [], None
    for line in open(a.contigs):
        if line.startswith(">"):
            if cur is not None: seqs.append("".join(buf))
            cur = 1; names.append(line[1:].split()[0]); buf = []
        else: buf.append(line.strip())
    seqs.append("".join(buf))
C = pd.read_csv(a.cand); T = pd.read_csv(a.train_cand); T = T[T.label >= 0].reset_index(drop=True)
DROP = {"contig", "pos", "group", "label", "prob"}
CNT = ["cmin", "cmean", "lmed", "rmed", "flank_min"]
def rel(D):
    D = D.copy(); den = D.cmed_contig + 1
    for c in CNT: D[c] = D[c] / den
    return D.drop(columns=["cmed_contig", "multi"])
def write_cut(path, cm):
    n = 0
    with open(path, "w") as o:
        for ci, s in enumerate(seqs):
            pts = [0] + sorted(set(p for p in cm.get(ci, []) if 0 < p < len(s))) + [len(s)]; n += len(pts) - 2
            for k in range(len(pts) - 1): o.write(f">{names[ci]}_p{k}\n{s[pts[k]:pts[k + 1]]}\n")
    return n
okk = C.label.values >= 0
for tag, (Tt, Cc) in {"xfer_raw": (T, C), "xfer_rel": (rel(T), rel(C))}.items():
    cols = [c for c in Tt.columns if c not in DROP and c in Cc.columns]
    wt = np.where(Tt.label.values == 1, min(20.0, (Tt.label == 0).sum() / max((Tt.label == 1).sum(), 1)), 1.0)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, random_state=SEED).fit(Tt[cols].astype(np.float32), Tt.label.values, sample_weight=wt)
    pr = m.predict_proba(Cc[cols].astype(np.float32))[:, 1]
    print(f"{tag}: AUROC {roc_auc_score(C.label.values[okk], pr[okk]):.3f}  AP {average_precision_score(C.label.values[okk], pr[okk]):.3f}", flush=True)
    for t in [float(x) for x in a.thrs.split(",")]:
        cm = defaultdict(list)
        for ci, p, q in zip(C.contig, C.pos, pr):
            if q >= t: cm[int(ci)].append(int(p))
        print(f"  {tag} threshold {t}: {write_cut(os.path.join(a.out_dir, f'{tag}_t{t}.fa'), cm):,} cuts", flush=True)
