"""flank_repeat_prob.py -- M6a corrector feature: repeat probability of the de Bruijn graph nodes that a breakpoint candidate's flanks touch.

For every candidate of cut_ml.py (candidates_scored.csv: contig = record index in --contigs, pos), take the --flank bp left
(seq[pos-flank:pos]) and right (seq[pos:pos+flank]) of pos, and look up each canonical --k-mer (default 31 = the BCALM k) in the BCALM
unitigs. The node classifier's repeat probability of every unitig that shares a k-mer with the flank is aggregated per flank:
  nprob_L_max / nprob_R_max   max node repeat probability over the distinct unitigs hit by the flank
  nprob_L_mean / nprob_R_mean mean over those distinct unitigs
  nprob_L_hit / nprob_R_hit   share of the flank's valid k-mers found in the graph (k-mers with a non-ACGT base are skipped)
  nprob_max / nprob_min       max / min of the two flank maxima
Candidates whose flank has no valid k-mer, or no hit, get NaN (HistGradientBoosting handles NaN).
Both inputs are reference-free: the unitig FASTA comes from the reads and the probabilities from the node classifier (e.g. the block-CV
preds CSV, columns id, prob). The output is keyed (contig, pos) for cut_ml.py --extra-feats.

Caveat (stacking): block-CV node probabilities of a node come from a model that did not see that node's block, but the corrector's
training candidates then carry probabilities from models that saw the corrector's test block. Node labels (RepeatMasker) and breakpoint
labels differ, so this is second-order; for a strictly nested version use the per-fold nested probabilities (gbm_cv_preds.py
--nested-out) and one run of this script per fold.

Memory (16 GB laptop): only the flank k-mers are kept as a sorted uint64 array; the unitigs are streamed in batches of --batch-bases,
their canonical k-mers computed with numpy and matched by searchsorted, so only the hits are stored.
usage: python flank_repeat_prob.py --contigs megahit_42x/final.contigs.fa --cand assembly_break_ml2/candidates_scored.csv \
         --unitigs work42/reads42.unitigs.fa --preds cv_results_42x70/graph_42x_cvs_base_preds.csv --out flank_nprob_42x.csv
"""
import argparse, sys, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--contigs", required=True, help="the contigs FASTA given to cut_ml.py (record order defines the contig index)")
ap.add_argument("--cand", required=True, help="candidates_scored.csv from cut_ml.py (columns contig, pos are used)")
ap.add_argument("--unitigs", required=True, help="BCALM unitig FASTA (first header token = node id)")
ap.add_argument("--preds", required=True, help="node predictions CSV with columns id, prob (e.g. block-CV preds)")
ap.add_argument("--prob-col", default="prob")
ap.add_argument("--flank", type=int, default=60); ap.add_argument("--k", type=int, default=31)
ap.add_argument("--batch-bases", type=int, default=20_000_000, help="unitig bases per numpy batch (memory ~ 40 bytes x this)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
K = a.k
if not 1 <= K <= 32: raise SystemExit("--k must be in 1..32 (2-bit packing in uint64)")
t0 = time.time()
LUT = np.full(256, 4, np.uint8)
for i, ch in enumerate("ACGT"): LUT[ord(ch)] = i; LUT[ord(ch.lower())] = i

def kmers(codes, K):
    """canonical k-mer codes at every start of a uint8 code array (4 = non-ACGT / separator) and a validity mask"""
    N = len(codes) - K + 1
    if N <= 0: return np.zeros(0, np.uint64), np.zeros(0, bool)
    bad = np.concatenate([[0], np.cumsum(codes == 4)]); valid = (bad[K:K + N] - bad[:N]) == 0
    c3 = np.minimum(codes, 3)
    f = np.zeros(N, np.uint64); r = np.zeros(N, np.uint64)
    for j in range(K):
        c = c3[j:j + N].astype(np.uint64); f = (f << np.uint64(2)) | c; r |= (np.uint64(3) - c) << np.uint64(2 * j)
    return np.minimum(f, r), valid

def read_fasta(path):
    names, seqs, buf, cur = [], [], [], None
    for line in open(path):
        if line.startswith(">"):
            if cur is not None: seqs.append("".join(buf))
            cur = line[1:].split()[0]; names.append(cur); buf = []
        else: buf.append(line.strip())
    if cur is not None: seqs.append("".join(buf))
    return names, seqs

# ---------- flank k-mers (query set) ----------
names, seqs = read_fasta(a.contigs)
C = pd.read_csv(a.cand, usecols=["contig", "pos"]).drop_duplicates(["contig", "pos"]).reset_index(drop=True)
if len(C) and C.contig.max() >= len(seqs): raise SystemExit(f"--cand contig index {C.contig.max()} >= {len(seqs)} contigs in {a.contigs}: wrong contigs file?")
FL = a.flank; nC = len(C)
parts = []   # flank f = 2*i (left) / 2*i+1 (right), joined with 'N' separators so no k-mer spans two flanks
for c, p in zip(C.contig.values, C.pos.values):
    s = seqs[c]; parts.append(s[max(0, p - FL):p]); parts.append(s[p:p + FL])
flen = np.array([len(x) for x in parts], np.int64)
cat = "N".join(parts).encode()
codes = LUT[np.frombuffer(cat, np.uint8)]
starts = np.concatenate([[0], np.cumsum(flen + 1)[:-1]])
qk, qv = kmers(codes, K)
owner = np.repeat(np.arange(len(parts), dtype=np.int64), flen + 1)[:len(qk)]
qk, qf = qk[qv], owner[qv]                 # valid flank k-mers and their flank
n_valid = np.bincount(qf, minlength=len(parts))
Q = np.unique(qk)
print(f"{nC:,} candidates, {len(qk):,} valid flank {K}-mers ({len(Q):,} distinct); "
      f"{int((n_valid == 0).sum()):,} of {len(parts):,} flanks have none", flush=True)
del codes, cat, parts

# ---------- stream the unitigs, keep the k-mers that occur in a flank ----------
P = pd.read_csv(a.preds, usecols=["id", a.prob_col])
prob_of = dict(zip(P["id"].astype(str), P[a.prob_col].astype(float)))
uprob, hit_k, hit_u = [], [], []
n_nonacgt = 0; n_bases = 0
def flush(batch, bid0):
    global n_nonacgt
    if not batch: return
    cat = "N".join(batch).encode(); codes = LUT[np.frombuffer(cat, np.uint8)]
    n_nonacgt += int((codes == 4).sum()) - (len(batch) - 1)
    km, v = kmers(codes, K)
    ln = np.array([len(x) for x in batch], np.int64)
    own = np.repeat(np.arange(bid0, bid0 + len(batch), dtype=np.int64), ln + 1)[:len(km)]
    km, own = km[v], own[v]
    i = np.searchsorted(Q, km); i[i == len(Q)] = 0; m = Q[i] == km
    hit_k.append(km[m]); hit_u.append(own[m].astype(np.int64))
batch, bsz, bid0, nu, cur, buf = [], 0, 0, 0, None, []
def end_record():
    global batch, bsz, bid0, n_bases
    s = "".join(buf); batch.append(s); bsz += len(s); n_bases += len(s)
    if bsz >= a.batch_bases: flush(batch, bid0); bid0 += len(batch); batch, bsz = [], 0
for line in open(a.unitigs):
    if line.startswith(">"):
        if cur is not None: end_record()
        cur = line[1:].split()[0]; uprob.append(prob_of.get(cur, np.nan)); nu += 1; buf = []
    else: buf.append(line.strip())
if cur is not None: end_record()
flush(batch, bid0)
uprob = np.array(uprob, float)
hk = np.concatenate(hit_k) if hit_k else np.zeros(0, np.uint64); hu = np.concatenate(hit_u) if hit_u else np.zeros(0, np.int64)
o = np.argsort(hk, kind="stable"); hk, hu = hk[o], hu[o]
print(f"{nu:,} unitigs ({n_bases:,} bp; {n_nonacgt:,} non-ACGT bases skipped); {np.isfinite(uprob).sum():,} have a probability in {a.preds}; "
      f"{len(hk):,} unitig k-mers match a flank k-mer", file=sys.stderr if n_nonacgt else sys.stdout, flush=True)
if len(hk) > len(np.unique(hk)):
    print(f"note: {len(hk) - len(np.unique(hk)):,} flank k-mers occur in more than one unitig (all are used)", flush=True)

# ---------- per flank: distinct unitigs hit -> max / mean probability, hit share ----------
lo = np.searchsorted(hk, qk, "left"); hi = np.searchsorted(hk, qk, "right"); nh = hi - lo
hit_share = np.bincount(qf, weights=(nh > 0).astype(float), minlength=len(n_valid)) / np.maximum(n_valid, 1)
hit_share[n_valid == 0] = np.nan
pf = np.repeat(qf, nh); pu = hu[np.repeat(lo, nh) + (np.arange(nh.sum()) - np.repeat(np.cumsum(nh) - nh, nh))]
pairs = np.unique(np.stack([pf, pu], 1), axis=0) if len(pf) else np.zeros((0, 2), np.int64)
pp = uprob[pairs[:, 1]] if len(pairs) else np.zeros(0)
okp = np.isfinite(pp); pf2, pp2 = pairs[okp, 0], pp[okp]
mx = np.full(len(n_valid), np.nan); mean = np.full(len(n_valid), np.nan)
if len(pf2):
    np.fmax.at(mx, pf2, pp2)
    cnt = np.bincount(pf2, minlength=len(n_valid)); sm = np.bincount(pf2, weights=pp2, minlength=len(n_valid))
    mean = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
L, R = slice(0, None, 2), slice(1, None, 2)
out = pd.DataFrame({"contig": C.contig.values, "pos": C.pos.values, "contig_name": [names[c] for c in C.contig.values],
                    "nprob_L_max": mx[L], "nprob_L_mean": mean[L], "nprob_L_hit": hit_share[L],
                    "nprob_R_max": mx[R], "nprob_R_mean": mean[R], "nprob_R_hit": hit_share[R]})
out["nprob_max"] = np.fmax(out.nprob_L_max, out.nprob_R_max); out["nprob_min"] = np.fmin(out.nprob_L_max, out.nprob_R_max)
out.to_csv(a.out, index=False, float_format="%.6g")
print(f"wrote {a.out}: {len(out):,} candidates, {int(out.nprob_max.notna().sum()):,} with a node probability on at least one flank; "
      f"median flank hit share L {np.nanmedian(out.nprob_L_hit) if out.nprob_L_hit.notna().any() else float('nan'):.3f}  "
      f"({time.time() - t0:.0f} s)")
