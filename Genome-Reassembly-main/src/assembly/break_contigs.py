"""break_contigs.py -- cut contigs where read support along the contig vanishes (windows with count <= --min-count).
A run of consecutive zero-support windows [first, last] (window starts) means the junction lies in [last, first + W): cut at the middle.
usage: python break_contigs.py --contigs X.fa --windows windows.csv --min-count 0 --out broken.fa [--min-run 1 --w 64 --min-frag 0]"""
import argparse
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
ap = argparse.ArgumentParser(); ap.add_argument("--contigs", required=True); ap.add_argument("--windows", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--min-count", type=int, default=0); ap.add_argument("--min-run", type=int, default=1)
ap.add_argument("--w", type=int, default=64); ap.add_argument("--min-frag", type=int, default=0, help="do not cut if a piece would be shorter than this")
a = ap.parse_args()
W = pd.read_csv(a.windows)
cuts = {}
for ci, g in W.groupby("contig"):
    g = g.sort_values("start"); low = (g["count"].values <= a.min_count); st = g.start.values
    i = 0
    while i < len(low):
        if low[i]:
            j = i
            while j + 1 < len(low) and low[j + 1]: j += 1
            if j - i + 1 >= a.min_run:
                lo, hi = st[j], st[i] + a.w                      # junction lies in [lo, hi)
                cuts.setdefault(ci, []).append(int((lo + hi) // 2) if hi > lo else int(lo))
            i = j + 1
        else: i += 1
_fa = _common("fasta")
if _fa is not None:
    names, seqs = _fa.read_fasta(a.contigs)
else:   # local copy (same output; tests/test_common.py)
    names, seqs, buf, cur = [], [], [], None
    for line in open(a.contigs):
        if line.startswith(">"):
            if cur is not None: seqs.append("".join(buf))
            cur = line[1:].split()[0]; names.append(cur); buf = []
        else: buf.append(line.strip())
    seqs.append("".join(buf))
n_cut = 0; out = open(a.out, "w")
for ci, s in enumerate(seqs):
    pts = [0] + sorted(cuts.get(ci, [])) + [len(s)]
    keep = [0]
    for p in pts[1:-1]:
        if p - keep[-1] >= a.min_frag and len(s) - p >= a.min_frag: keep.append(p); n_cut += 1
    keep.append(len(s))
    for k in range(len(keep) - 1):
        out.write(f">{names[ci]}_p{k}\n{s[keep[k]:keep[k + 1]]}\n")
print(f"{len(seqs):,} contigs -> cut {n_cut:,} times (min-count {a.min_count}, min-run {a.min_run}); wrote {a.out}")
