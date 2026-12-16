"""contig_window_support.py -- read support along contigs: for every window of W bases (every STEP bases) of every contig, the number of
reads that contain the window exactly (either strand). A correct stretch is crossed by reads everywhere; a misjoin (two distant sequences glued
together) has windows straddling the junction that NO read contains. Reference-free.
usage: cat frag_1.fastq frag_2.fastq | python contig_window_support.py --contigs megahit_42x/final.contigs.fa --out windows_mh.csv [--w 64 --step 16]"""
import argparse, os, subprocess, sys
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
ap = argparse.ArgumentParser(); ap.add_argument("--contigs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--reads", default="-"); ap.add_argument("--w", type=int, default=64); ap.add_argument("--step", type=int, default=16)
ap.add_argument("--binary", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "read_support"))
ap.add_argument("--tmp", default=None, help="scratch dir for the window queries/counts (default: window_tmp_<pid>, unique per run and removed afterwards)")
a = ap.parse_args()
auto_tmp = a.tmp is None
if auto_tmp: a.tmp = f"window_tmp_{os.getpid()}"   # unique per run so concurrent runs do not overwrite each other's q.txt
_fa = _common("fasta")
if _fa is not None:
    names, seqs = _fa.read_fasta(a.contigs, upper=True)
else:   # local copy (same output)
    names, seqs, buf, cur = [], [], [], None
    for line in open(a.contigs):
        if line.startswith(">"):
            if cur is not None: seqs.append("".join(buf).upper())
            cur = line[1:].split()[0]; names.append(cur); buf = []
        else: buf.append(line.strip())
    seqs.append("".join(buf).upper())
rows, qs = [], []
for ci, s in enumerate(seqs):
    L = len(s)
    if L < a.w: continue
    starts = list(range(0, L - a.w + 1, a.step))
    if starts[-1] != L - a.w: starts.append(L - a.w)         # always include the last window
    for p in starts:
        w = s[p:p + a.w]
        if set(w) <= set("ACGT"):
            qs.append(w); rows.append((ci, p, L))
print(f"{len(seqs):,} contigs, {len(qs):,} windows of {a.w} bp (step {a.step})", flush=True)
os.makedirs(a.tmp, exist_ok=True)
open(f"{a.tmp}/q.txt", "w").write("\n".join(qs) + "\n"); del qs
src = open(a.reads, "rb") if a.reads != "-" else sys.stdin.buffer
subprocess.run([a.binary, "--seqs", f"{a.tmp}/q.txt", "--out", f"{a.tmp}/c.txt"], stdin=src, check=True)
try:   # same array as np.loadtxt(..., dtype=np.int64) (0-d for one line, empty for none), parsed by the faster pandas C engine
    cnt = pd.read_csv(f"{a.tmp}/c.txt", header=None, dtype=np.int64, engine="c").iloc[:, 0].to_numpy()
except pd.errors.EmptyDataError:
    cnt = np.empty(0, dtype=np.int64)
if cnt.size == 1: cnt = cnt.reshape(())
if auto_tmp:
    import shutil; shutil.rmtree(a.tmp, ignore_errors=True)
df = pd.DataFrame(rows, columns=["contig", "start", "length"]); df["name"] = [names[c] for c in df.contig]; df["count"] = cnt
df.to_csv(a.out, index=False)
print(f"windows with zero support: {(cnt == 0).sum():,} ({(cnt == 0).mean() * 100:.2f}%); median count {np.median(cnt):.0f}; wrote {a.out}")
