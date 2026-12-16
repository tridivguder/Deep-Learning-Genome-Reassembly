"""end_multiplicity_labels.py -- assembly-relevant labels: does the unitig's END k-mer occur more than once in the reference?
In a De Bruijn graph a join can only be ambiguous where the k-mer at a unitig end is shared by several places in the genome.
  label 1 (repeat) : left or right end 31-mer occurs >= 2 times in the reference (both strands, canonical)
  label 0 (unique) : both end 31-mers occur exactly once
  label -1         : otherwise (an end is absent from the reference: variant/error) or the unitig has no reference position
Writes <out-dir>/ (features, edges, unitigs linked; nodes_labels.csv with the new label, same ref_pos and fixed split rule) and
compares with the old RepeatMasker-based label and with the existing classifier's held-out predictions (no retraining).
usage: python end_multiplicity_labels.py --graph-dir graph_42x_cov70 --unitigs work42/reads42.unitigs.fa --ref genome.fasta \
         --preds cv_results_42x70/graph_42x_cvs_base_preds.csv --out-dir graph_42x_endmult
"""
import argparse, os, sys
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
from sklearn.metrics import roc_auc_score, matthews_corrcoef, accuracy_score, balanced_accuracy_score, confusion_matrix

K = 31
ap = argparse.ArgumentParser()
ap.add_argument("--graph-dir", required=True); ap.add_argument("--unitigs", required=True); ap.add_argument("--ref", required=True)
ap.add_argument("--preds", default=""); ap.add_argument("--out-dir", required=True)
ap.add_argument("--min-len", type=int, default=64); ap.add_argument("--block-size", type=int, default=5_000_000)
a = ap.parse_args()

LUT = np.full(256, 4, np.uint8)
for i, ch in enumerate("ACGT"):
    LUT[ord(ch)] = i; LUT[ord(ch.lower())] = i

def kmer_codes(M):
    """M: (Q, K) uint8 base codes -> canonical uint64 k-mer values"""
    fwd = np.zeros(len(M), np.uint64); rc = np.zeros(len(M), np.uint64)
    for j in range(K):
        c = M[:, j].astype(np.uint64)
        fwd = (fwd << np.uint64(2)) | c
        rc |= (np.uint64(3) - c) << np.uint64(2 * j)
    return np.minimum(fwd, rc)

# ---- reference canonical k-mers, sorted ----
# memory (E4): the sequence is streamed into one bytearray (no list of lines), and the canonical k-mers are built in chunks of
# positions with in-place ops straight into one preallocated array. Same values in the same order as the whole-array version,
# so the sorted array and every output are unchanged; peak memory is about 10 bytes/bp instead of about 45.
CHUNK = 1 << 22
_seq = bytearray()
for line in open(a.ref):
    _seq += ("N" * K).encode() if line.startswith(">") else line.strip().encode()
ref = LUT[np.frombuffer(_seq, np.uint8)]; del _seq
n = len(ref) - K + 1
print(f"reference: {len(ref):,} bp, {n:,} windows")
valid = np.empty(n, bool)                     # window has no non-ACGT base
for s in range(0, n, CHUNK):
    e = min(n, s + CHUNK)
    bad = np.concatenate([[0], np.cumsum(ref[s:e + K - 1] == 4, dtype=np.int32)])
    valid[s:e] = (bad[K:] - bad[:-K]) == 0
can = np.empty(int(valid.sum()), np.uint64); o = 0
for s in range(0, n, CHUNK):
    e = min(n, s + CHUNK); m = e - s
    fwd = np.zeros(m, np.uint64); rc = np.zeros(m, np.uint64); c = np.empty(m, np.uint64)
    for j in range(K):
        np.copyto(c, np.minimum(ref[s + j:e + j], 3))
        fwd <<= np.uint64(2); fwd |= c
        np.subtract(np.uint64(3), c, out=c); c <<= np.uint64(2 * j); rc |= c
    np.minimum(fwd, rc, out=fwd); del rc, c
    v = fwd[valid[s:e]]; can[o:o + len(v)] = v; o += len(v); del fwd, v
del valid
can.sort()
print(f"{len(can):,} valid reference k-mers (sorted)")

# ---- unitig ends ----
_fa, _bl = _common("fasta"), _common("blocks")
if _fa is not None:
    seq = _fa.fasta_dict(a.unitigs, int_ids=True)
else:   # local copy (same output; tests/test_common.py)
    seq = {}; cur = None; buf = []
    for line in open(a.unitigs):
        if line.startswith(">"):
            if cur is not None: seq[cur] = "".join(buf)
            cur, buf = int(line[1:].split()[0]), []
        else:
            buf.append(line.strip())
    seq[cur] = "".join(buf)
F = pd.read_csv(os.path.join(a.graph_dir, "nodes_features.csv"))
L = pd.read_csv(os.path.join(a.graph_dir, "nodes_labels.csv"), low_memory=False).set_index("id").loc[F["id"].values].reset_index()
elig = np.where((L.ref_pos.values >= 0) & np.array([len(seq[i]) >= a.min_len for i in L["id"].values]))[0]
ids = L["id"].values[elig]
left = "".join(seq[i][:K] for i in ids); right = "".join(seq[i][-K:] for i in ids)
n_bad_end = [0, 0]   # [end k-mers containing a non-ACGT base, non-ACGT bases in them]
def count(s):
    M = LUT[np.frombuffer(s.encode(), np.uint8)].reshape(-1, K)
    bad_ = M == 4; n_bad_end[0] += int(bad_.any(1).sum()); n_bad_end[1] += int(bad_.sum())
    q = kmer_codes(np.minimum(M, 3))
    return np.searchsorted(can, q, "right") - np.searchsorted(can, q, "left")
mL, mR = count(left), count(right)
print(f"WARNING: {n_bad_end[0]:,} unitig end {K}-mers contain non-ACGT bases ({n_bad_end[1]:,} bases); they are read as T when looked up "
      f"in the reference (the reference side skips such k-mers)" if n_bad_end[0] else f"note: no non-ACGT bases in the unitig end {K}-mers",
      file=sys.stderr, flush=True)
print(f"eligible unitigs (>= {a.min_len} bp, with reference position): {len(ids):,}")
print("end-multiplicity histogram (max over the two ends): 0:%d  1:%d  2-4:%d  5-19:%d  >=20:%d" % tuple(
    int(x) for x in (np.sum(np.maximum(mL, mR) == 0), np.sum(np.maximum(mL, mR) == 1), np.sum((np.maximum(mL, mR) >= 2) & (np.maximum(mL, mR) < 5)),
                     np.sum((np.maximum(mL, mR) >= 5) & (np.maximum(mL, mR) < 20)), np.sum(np.maximum(mL, mR) >= 20))))
new = np.full(len(L), -1, np.int64); src = np.array(["short_or_unplaced"] * len(L), dtype=object)
mx = np.maximum(mL, mR)
lab = np.where(mx >= 2, 1, np.where((mL == 1) & (mR == 1), 0, -1))
new[elig] = lab
src[elig] = np.where(lab == 1, "end_multi", np.where(lab == 0, "end_unique", "end_absent"))
if _bl is not None:
    split = _bl.fixed_split(L.ref_pos.values, new, a.block_size)
else:   # local copy (same output; tests/test_common.py)
    blk = (L.ref_pos.values // a.block_size) % 5
    split = np.where(new >= 0, np.where(blk == 4, 2, np.where(blk == 3, 1, 0)), -1)
print(f"new labels: repeat {int((new == 1).sum()):,}  unique {int((new == 0).sum()):,}  "
      f"-> repeat share {np.mean(new[new >= 0] == 1)*100:.1f}%  (old: {np.mean(L.label.values[L.label.values >= 0] == 1)*100:.1f}%)")

# ---- compare with the old label ----
old = L.label.values; both = (old >= 0) & (new >= 0)
print("\nold label (rows) vs new label (cols), nodes labelled in both:")
ct = pd.crosstab(L.label_src.values[both], new[both]); ct.columns = ["new unique", "new repeat"]; print(ct)
print(f"agreement {np.mean(old[both] == new[both])*100:.1f}%")

# ---- the existing classifier against the new label (no retraining) ----
if a.preds:
    P = pd.read_csv(a.preds).set_index("id").loc[L["id"].values]
    p = P.prob.values; m = new >= 0
    pred = (p[m] >= 0.5).astype(int)
    print(f"\nexisting classifier (trained on RepeatMasker labels) scored on the NEW labels, n={int(m.sum()):,}:")
    print(f"  accuracy {accuracy_score(new[m], pred):.3f}  balanced acc {balanced_accuracy_score(new[m], pred):.3f}  MCC {matthews_corrcoef(new[m], pred):.3f}  AUROC {roc_auc_score(new[m], p[m]):.3f}")
    print("  confusion [[TN FP][FN TP]] (repeat = positive):", confusion_matrix(new[m], pred).tolist())
    m2 = both
    print(f"  same nodes, OLD labels: accuracy {accuracy_score(old[m2], (p[m2] >= 0.5)):.3f}  MCC {matthews_corrcoef(old[m2], (p[m2] >= 0.5)):.3f}  AUROC {roc_auc_score(old[m2], p[m2]):.3f}")

# ---- write the relabelled graph dir ----
os.makedirs(a.out_dir, exist_ok=True)
out = L.copy(); out["label"] = new; out["label_src"] = src; out["split"] = split
out.to_csv(os.path.join(a.out_dir, "nodes_labels.csv"), index=False)
for f in ("nodes_features.csv", "edges.csv"):
    d = os.path.join(a.out_dir, f)
    if not os.path.exists(d): os.symlink(os.path.abspath(os.path.join(a.graph_dir, f)), d)
d = os.path.join(a.out_dir, os.path.basename(a.unitigs))
if not os.path.exists(d): os.symlink(os.path.abspath(a.unitigs), d)
print(f"\nwrote {a.out_dir}/nodes_labels.csv (+ links to features, edges, unitigs)")
