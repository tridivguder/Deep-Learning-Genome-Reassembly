"""
build_graph_and_labels.py

Turn a BCALM2 unitig graph + a minimap2 PAF (unitigs vs reference) + a UCSC
RepeatMasker table into GNN-ready files.

Inputs
  --unitigs  reads.unitigs.fa        BCALM2 output (headers carry LN, KC, km, L: links)
  --paf      unitigs_vs_ref.paf      minimap2 unitigs -> reference
  --rmsk     rmsk_chr14.txt          UCSC rmsk rows for one chromosome (tab-separated)

Outputs (in --out-dir)
  nodes_features.csv   MODEL INPUTS ONLY (reference-free): length, coverage, GC, degrees
  nodes_labels.csv     labels + reference-derived columns (NEVER feed these to the model)
  edges.csv            u,v,weight (undirected, de-duplicated, no self loops)

Labels: 0 = unique, 1 = repeat, 2 = error, -1 = unlabeled (masked out of the loss)
Only unitigs with length >= --min-label-len are labeled; shorter ones stay in the
graph as unlabeled context.

Usage
  python build_graph_and_labels.py --unitigs reads.unitigs.fa \
      --paf unitigs_vs_ref.paf --rmsk rmsk_chr14.txt --out-dir graph_7x
"""
import argparse
import csv
import math
import os
from collections import Counter, defaultdict

import numpy as np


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


_bl = _common("blocks")   # E7: shared split rule (None -> the local copy in main)

FLIP = {"+": "-", "-": "+"}


def gc_of(seq_parts):
    s = "".join(seq_parts).upper()
    return (s.count("G") + s.count("C")) / max(len(s), 1)


def parse_unitigs(path):
    length, kc, km, gc = {}, {}, {}, {}
    links = []
    cur, seq = None, []
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if cur is not None:
                    gc[cur] = gc_of(seq)
                parts = line[1:].split()
                cur, seq = int(parts[0]), []
                for tok in parts[1:]:
                    if tok.startswith("LN:i:"):
                        length[cur] = int(tok[5:])
                    elif tok.startswith("KC:i:"):
                        kc[cur] = int(tok[5:])
                    elif tok.startswith("km:f:"):
                        km[cur] = float(tok[5:])
                    elif tok.startswith("L:"):
                        _, su, v, sv = tok.split(":")
                        links.append((cur, su, int(v), sv))
            else:
                seq.append(line.strip())
    if cur is not None:
        gc[cur] = gc_of(seq)
    return length, kc, km, gc, links


def build_edges(links):
    """Each link appears from both sides in BCALM output; keep one per pair of
    equivalent orientations. Returns canonical links."""
    seen = set()
    for u, su, v, sv in links:
        a = (u, su, v, sv)
        b = (v, FLIP[sv], u, FLIP[su])
        seen.add(min(a, b))
    return seen


def end_degrees(canon):
    """Degree at each end of every unitig. A link leaves u from its right end if
    su is '+', else its left end; it enters v at its left end if sv is '+',
    else its right end."""
    left, right = Counter(), Counter()
    for u, su, v, sv in canon:
        if su == "+":
            right[u] += 1
        else:
            left[u] += 1
        if sv == "+":
            left[v] += 1
        else:
            right[v] += 1
    return left, right


def load_rmsk(path, chrom, ref_len):
    covered = np.zeros(ref_len, dtype=bool)
    fam_id = np.zeros(ref_len, dtype=np.uint16)
    names = ["none"]
    index = {}
    n_rows = 0
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 13 or p[5] != chrom:
                continue
            s, e = int(p[6]), min(int(p[7]), ref_len)
            key = f"{p[11]}/{p[12]}"
            if key not in index:
                index[key] = len(names)
                names.append(key)
            covered[s:e] = True
            fam_id[s:e] = index[key]
            n_rows += 1
    print(f"RepeatMasker rows used: {n_rows:,}  "
          f"({covered.mean() * 100:.1f}% of the reference masked)")
    return covered, fam_id, names


def read_paf(path, min_len, min_cov, min_id):
    hits = defaultdict(list)
    raw = Counter()
    with open(path) as f:
        for line in f:
            p = line.split("\t", 12)
            qlen = int(p[1])
            if qlen < min_len:
                continue
            q = int(p[0])
            raw[q] += 1
            qcov = (int(p[3]) - int(p[2])) / qlen
            blk = int(p[10])
            ident = int(p[9]) / blk if blk else 0.0
            if qcov >= min_cov and ident >= min_id:
                hits[q].append((int(p[7]), int(p[8]), ident))
    return hits, raw


def dedupe(hs):
    kept = []
    for s, e, i in sorted(hs, key=lambda x: -x[2]):
        dup = False
        for s2, e2, _ in kept:
            ov = min(e, e2) - max(s, s2)
            if ov > 0.5 * min(e - s, e2 - s2):
                dup = True
                break
        if not dup:
            kept.append((s, e, i))
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unitigs", required=True)
    ap.add_argument("--paf", required=True)
    ap.add_argument("--rmsk", required=True)
    ap.add_argument("--rmsk-chrom", default="chr14")
    ap.add_argument("--ref-len", type=int, default=107349540)
    ap.add_argument("--out-dir", default="graph_out")
    ap.add_argument("--min-label-len", type=int, default=64)
    ap.add_argument("--min-cov", type=float, default=0.9,
                    help="min fraction of the unitig covered by an alignment")
    ap.add_argument("--min-id", type=float, default=0.9)
    ap.add_argument("--rm-repeat", type=float, default=0.5,
                    help="RepeatMasker overlap fraction at/above which a unitig is repeat")
    ap.add_argument("--rm-unique", type=float, default=0.1,
                    help="overlap at/below which a single-hit unitig is unique")
    ap.add_argument("--error-km", type=float, default=3.0,
                    help="unmapped unitigs with mean k-mer abundance <= this are error")
    ap.add_argument("--block-size", type=int, default=5_000_000,
                    help="genomic block size for the train/val/test split")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("Parsing unitigs...")
    length, kc, km, gc, links = parse_unitigs(args.unitigs)
    ids = sorted(length)
    canon = build_edges(links)
    left, right = end_degrees(canon)
    print(f"  {len(ids):,} unitigs, {len(canon):,} canonical links")

    print("Loading RepeatMasker...")
    covered, fam_id, fam_names = load_rmsk(args.rmsk, args.rmsk_chrom, args.ref_len)

    print("Reading alignments...")
    hits, raw = read_paf(args.paf, args.min_label_len, args.min_cov, args.min_id)

    # ---- features (reference-free) ----
    with open(os.path.join(args.out_dir, "nodes_features.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "length", "len_log", "kc_log", "cov_log", "gc",
                    "deg_left", "deg_right", "deg_total"])
        for i in ids:
            dl, dr = left[i], right[i]
            w.writerow([i, length[i], f"{math.log1p(length[i]):.5f}",
                        f"{math.log1p(kc[i]):.5f}", f"{math.log1p(km[i]):.5f}",
                        f"{gc[i]:.4f}", dl, dr, dl + dr])

    # ---- labels (use the reference; never model inputs) ----
    src_counts, lab_counts, split_counts = Counter(), Counter(), Counter()
    with open(os.path.join(args.out_dir, "nodes_labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "label_src", "n_hits", "rm_frac",
                    "rep_family", "ref_pos", "split"])
        for i in ids:
            label, src, n, rm_frac, fam, pos, split = -1, "short", 0, 0.0, "", -1, -1
            if length[i] >= args.min_label_len:
                hs = dedupe(hits.get(i, []))
                n = len(hs)
                if n == 0:
                    if raw[i] > 0:
                        label, src = -1, "partial_hit"
                    elif km[i] <= args.error_km:
                        label, src = 2, "unmapped_lowcov"
                    else:
                        label, src = -1, "unmapped_supported"
                else:
                    best = (0.0, "")
                    for s, e, _ in hs:
                        seg = covered[s:e]
                        frac = float(seg.mean()) if seg.size else 0.0
                        ids_in = fam_id[s:e]
                        ids_in = ids_in[ids_in > 0]
                        fname = (fam_names[int(np.bincount(ids_in).argmax())]
                                 if ids_in.size else "")
                        if frac >= best[0]:
                            best = (frac, fname)
                    rm_frac, fam = best
                    pos = hs[0][0]
                    if n >= 2:
                        label, src = 1, "multi_hit"
                    elif rm_frac >= args.rm_repeat:
                        label, src = 1, "rmsk"
                    elif rm_frac <= args.rm_unique:
                        label, src = 0, "single_hit_clean"
                    else:
                        label, src = -1, "boundary"
                    if label >= 0 and _bl is not None:
                        split = _bl.fixed_split(pos, label, args.block_size)
                    elif label >= 0:   # local copy (same output; tests/test_common.py)
                        b = (pos // args.block_size) % 5
                        split = 2 if b == 4 else (1 if b == 3 else 0)
            lab_counts[label] += 1
            src_counts[src] += 1
            split_counts[split] += 1
            w.writerow([i, label, src, n, f"{rm_frac:.3f}", fam, pos, split])

    # ---- edges ----
    pairs = {}
    for u, su, v, sv in canon:
        if u == v:
            continue
        key = (min(u, v), max(u, v))
        wgt = min(km[u], km[v])
        if key not in pairs or wgt > pairs[key]:
            pairs[key] = wgt
    with open(os.path.join(args.out_dir, "edges.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["u", "v", "weight"])
        for (u, v), wgt in pairs.items():
            w.writerow([u, v, f"{wgt:.3f}"])

    names = {0: "unique", 1: "repeat", 2: "error", -1: "unlabeled"}
    print("\nLabel counts:")
    for k in (0, 1, 2, -1):
        print(f"  {names[k]:10s} {lab_counts[k]:>10,}")
    print("Label sources:")
    for k, v in src_counts.most_common():
        print(f"  {k:20s} {v:>10,}")
    print("Split (0 train / 1 val / 2 test / -1 unlabeled):",
          dict(sorted(split_counts.items())))
    print(f"Edges written: {len(pairs):,}")
    print(f"Files in {args.out_dir}/")


if __name__ == "__main__":
    main()
