"""homology_features.py -- reference-free homology evidence from the unitig set itself.
For each unitig, the share of its INTERIOR k-mers (not lying fully inside the 30 bp overlap with a neighbour) that also occur in the
interior of a DIFFERENT unitig (either strand), for k = 17 and 21, plus how many other unitigs share them.  Diverged repeat copies are
distinct unitigs at k = 31 but still share shorter k-mers; this needs no reference.
usage: python homology_features.py --unitigs work42/reads42.unitigs.fa --out homology_42x.csv"""
import argparse, sys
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

ap = argparse.ArgumentParser(); ap.add_argument("--unitigs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ks", default="17,21"); ap.add_argument("--overlap", type=int, default=30)
a = ap.parse_args()
LUT = np.full(256, 4, np.uint8)
for i, ch in enumerate("ACGT"): LUT[ord(ch)] = i; LUT[ord(ch.lower())] = i

_fa = _common("fasta")
if _fa is not None:
    ids, seqs = _fa.read_fasta(a.unitigs, int_ids=True)
else:   # local copy (same output; tests/test_common.py)
    ids, seqs, cur, buf = [], [], None, []
    for line in open(a.unitigs):
        if line.startswith(">"):
            if cur is not None: seqs.append("".join(buf))
            cur = int(line[1:].split()[0]); ids.append(cur); buf = []
        else: buf.append(line.strip())
    seqs.append("".join(buf))
ids = np.array(ids); lens = np.array([len(s) for s in seqs])
print(f"{len(ids):,} unitigs, {lens.sum():,} bp")
OWN_BITS = 21
assert len(ids) < (1 << OWN_BITS), (f"{len(ids):,} unitigs >= 2^{OWN_BITS} = {1 << OWN_BITS:,}: the owner index no longer fits in the "
                                    f"{OWN_BITS} low bits of the packed (k-mer << {OWN_BITS}) | owner key; raise OWN_BITS (and lower max K)")
for _K in [int(x) for x in a.ks.split(",")]:
    assert 2 * _K + OWN_BITS <= 64, (f"k = {_K} is too large: a {_K}-mer needs {2 * _K} bits and the owner {OWN_BITS} bits, more than the 64-bit "
                                     f"packed key; use k <= {(64 - OWN_BITS) // 2}")
codes = LUT[np.frombuffer("".join(seqs).encode(), np.uint8)]
n_nonacgt = int((codes == 4).sum())
print(f"WARNING: {n_nonacgt:,} non-ACGT bases in the unitigs; they are counted as T in the k-mers" if n_nonacgt
      else "note: unitigs contain no non-ACGT bases", file=sys.stderr, flush=True)
codes = np.minimum(codes, 3).astype(np.uint8)
starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
out = pd.DataFrame({"id": ids})
CHUNK = 1 << 22   # positions per chunk of the k-mer build (E4 memory)

for K in [int(x) for x in a.ks.split(",")]:
    print(f"k = {K}: building canonical k-mers ...", flush=True)
    N = len(codes) - K + 1
    # memory (E4): positions are processed in chunks (owner / position-in-unitig from a searchsorted on the unitig starts instead of
    # full-length repeat arrays; in-place fwd / rc / min), and only the kept packed keys go into one preallocated array. Same keys as
    # the old whole-array version, so the sorted key array and every output are unchanged.
    def _chunk_keep(s, e):
        own_c = np.searchsorted(starts, np.arange(s, e), "right") - 1   # unitig holding position p (empty unitigs never match)
        pos_in = np.arange(s, e) - starts[own_c]; L_of = lens[own_c]
        return own_c, (pos_in >= a.overlap + 1 - K) & (pos_in <= L_of - a.overlap - 1) & (pos_in + K <= L_of)
    n_keep = sum(int(_chunk_keep(s, min(N, s + CHUNK))[1].sum()) for s in range(0, N, CHUNK))
    key = np.empty(n_keep, np.uint64); o = 0
    for s in range(0, N, CHUNK):
        e = min(N, s + CHUNK); m = e - s
        own_c, kc = _chunk_keep(s, e)
        fwd = np.zeros(m, np.uint64); rc = np.zeros(m, np.uint64); c = np.empty(m, np.uint64)
        for j in range(K):
            np.copyto(c, codes[s + j:e + j]); fwd <<= np.uint64(2); fwd |= c
            np.subtract(np.uint64(3), c, out=c); c <<= np.uint64(2 * j); rc |= c
        np.minimum(fwd, rc, out=fwd); del rc, c
        v = fwd[kc]; v <<= np.uint64(OWN_BITS); v |= own_c[kc].astype(np.uint64)
        key[o:o + len(v)] = v; o += len(v); del fwd, v, own_c, kc
    key.sort()
    own = np.empty(len(key), np.int64); np.bitwise_and(key, np.uint64((1 << OWN_BITS) - 1), out=own, casting="unsafe")
    key >>= np.uint64(OWN_BITS); kmer = key; del key
    newgrp = np.concatenate([[True], kmer[1:] != kmer[:-1]])
    gid = np.cumsum(newgrp); gid -= 1
    newown = newgrp | np.concatenate([[True], own[1:] != own[:-1]])          # a new (kmer, owner) pair
    del kmer
    n_owners = np.add.reduceat(newown.astype(np.int32), np.flatnonzero(newgrp))   # distinct owners per k-mer
    per = n_owners[gid]; del gid                                              # per k-mer occurrence
    first = newown                                                            # count each (kmer, owner) once
    df = pd.DataFrame({"o": own[first], "shared": (per[first] >= 2).astype(np.float32), "n": per[first].astype(np.float32)})
    del own, per, first, newown, newgrp, n_owners                             # not needed by the groupby (memory, E4)
    g = df.groupby("o")
    r = pd.DataFrame({f"h{K}_n": g.size(), f"h{K}_frac": g.shared.mean(), f"h{K}_copies_log": np.log(g.n.mean()), f"h{K}_max_log": np.log(g.n.max())})
    r.index = ids[r.index.values]
    out = out.merge(r, left_on="id", right_index=True, how="left")
    print(f"  unitigs with interior k-mers: {int(r.shape[0]):,}; mean shared share {r[f'h{K}_frac'].mean():.3f}", flush=True)
    del df, g, r                                                              # free before the next k (memory, E4)
out = out.fillna(0.0)
out.to_csv(a.out, index=False); print("wrote", a.out)
