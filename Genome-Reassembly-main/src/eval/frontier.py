"""frontier.py -- misassemblies vs N50 frontier metric with bootstrap uncertainty (implementation_plan V2).

Per method (QUAST columns named <method>_t<thr>, the same regex and threshold parsing as frontier_summary.py):
  - misassemblies interpolated log-linearly on a common N50 grid (identical to frontier_summary.py's matched-N50 table),
  - area metric = mean log10(misassemblies) over the grid (lower is better; only defined if the grid lies in the method's N50 range),
  - bootstrap 95% CIs by resampling contigs (--boot replicates), and paired differences between two methods (--compare A,B).
Columns that do not match <method>_t<thr> (e.g. the original assembly mh_raw) are reported as single points (N50, misassemblies, CI).

Bootstrap unit: the ORIGINAL contig (parent). Pieces of a cut assembly are mapped to their parent (cut_ml.py names pieces <name>_p<k>,
metaMIC/build_full.py names them <name>_<k>), so every replicate reweights the same parents in every assembly; that makes the bootstrap
paired across thresholds and methods. Give --parents <original contigs FASTA> for exact mapping (otherwise only a trailing _p<k> is
stripped, and metaMIC pieces become their own units: still a valid bootstrap but less tightly paired).
Per-contig misassembly counts are read from QUAST's <report dir>/contigs_reports/contigs_report_<label>.stdout (the "CONTIG: name (Nbp)"
blocks and their "Extensive misassembly (...)" lines), falling back to contigs_report_<label>.mis_contigs.info. Per-contig lengths come
from the assembly FASTAs (--fasta name=path ... or --fasta-dir), else from the CONTIG lines of the .stdout. Contigs < --min-contig are
dropped (QUAST --min-contig 100). If per-contig data is missing for an assembly, its CIs are left empty (point estimate only) and a
warning says so; every method containing such an assembly then has no CI.

usage: python frontier.py --report quast/report.tsv [--report other/report.tsv] --grid auto --fasta-dir cut_fastas --parents megahit_42x/final.contigs.fa
                          --boot 1000 --compare mlcut,metamic --out frontier_metric.csv
"""
import argparse, csv, glob, os, re, sys
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--report", action="append", required=True, help="QUAST report.tsv (repeatable; columns are merged)")
ap.add_argument("--grid", default="", help="comma list, or 'auto' = 8 log-spaced points over the overlap of all models' N50 ranges "
                "(as frontier_summary.py). Default 1000,1100,...,1500")
ap.add_argument("--fasta", nargs="*", default=[], help="name=path pairs: the assembly FASTA of each QUAST column (for contig lengths)")
ap.add_argument("--fasta-dir", default="", help="directory of the assembly FASTAs; <label>.fa/.fasta/.fna is used for QUAST column <label>")
ap.add_argument("--parents", default="", help="original (uncut) contigs FASTA, used to map pieces to their parent contig (bootstrap unit)")
ap.add_argument("--min-contig", type=int, default=100)
ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--compare", action="append", default=[], help="A,B: paired difference A - B of the area metric and of log10 misassemblies "
                "at each grid point (repeatable)")
ap.add_argument("--methods", default="", help="comma list of methods to keep (default: all)")
ap.add_argument("--out", default="frontier_metric.csv")
a = ap.parse_args()


def parse_thr(s):
    """threshold tag -> float (copied from frontier_summary.py). With a dot it is taken literally (0.5 -> 0.5); without one a decimal
    point goes after the first digit (05 -> 0.5, 035 -> 0.35, 15 -> 1.5, 1 -> 1.0)."""
    if "." in s or len(s) < 2: return float(s)
    return float(s[0] + "." + s[1:])
num = lambda s: float(s.replace(",", ""))
RX = r"(\w+?)_t([\d.]+)$"   # frontier_summary.py's column regex

# ---------- QUAST reports ----------
cols = {}   # label -> dict(N50, mis, NGA50, dir)
for rp in a.report:
    r = list(csv.reader(open(rp), delimiter="\t")); names = r[0][1:]
    rows = {x[0]: dict(zip(names, x[1:])) for x in r[1:]}
    for n in names:
        if n in cols: print(f"WARNING: column {n} appears in several reports; using the one in {rp}", file=sys.stderr)
        ng = rows.get("NGA50", {}).get(n, "-")
        cols[n] = {"N50": num(rows["N50"][n]), "mis": num(rows["# misassemblies"][n]),
                   "NGA50": num(ng) if ng not in ("-", "") else float("nan"), "dir": os.path.dirname(os.path.abspath(rp))}
keep = set(x for x in a.methods.split(",") if x)
by, single = {}, {}
for n, c in cols.items():
    m = re.match(RX, n)
    if m:
        if keep and m.group(1) not in keep: continue
        by.setdefault(m.group(1), []).append((parse_thr(m.group(2)), n))
    elif not keep or n in keep: single[n] = n
for m in by: by[m].sort()

# ---------- grid (same rules as frontier_summary.py) ----------
grid = [1000, 1100, 1200, 1300, 1400, 1500]
if a.grid.strip().lower() == "auto":
    if not by: raise SystemExit("--grid auto: no <model>_t<thr> columns found in the report")
    lo = max(min(cols[n]["N50"] for _, n in v) for v in by.values()); hi = min(max(cols[n]["N50"] for _, n in v) for v in by.values())
    if not lo < hi: raise SystemExit(f"--grid auto: the models' N50 ranges do not overlap (overlap would be {lo:.0f}..{hi:.0f}); pass --grid explicitly")
    grid = sorted(set(int(round(g)) for g in np.geomspace(lo, hi, 8)))
    grid = [min(max(g, int(np.ceil(lo))), int(np.floor(hi))) for g in grid]
    print(f"--grid auto: {len(grid)} log-spaced N50 points over the common range {lo:.0f}..{hi:.0f}: {grid}")
elif a.grid.strip():
    grid = [float(x) for x in a.grid.split(",") if x.strip()]
    grid = [int(g) if g == int(g) else g for g in grid]
G = np.array(grid, float)

def interp(n50s, miss, extrap=False):
    """frontier_summary.py's rule: sort by N50, interpolate log(max(mis,1)) linearly in N50; nan outside the model's N50 range.
    extrap=True (bootstrap replicates only): a grid point outside the replicate's N50 range is extrapolated log-linearly from the end
    segment, so replicates whose range shrinks slightly do not drop out at the grid edges (that would bias the CI)."""
    o = np.argsort(n50s, kind="stable"); x = np.asarray(n50s, float)[o]; y = np.log(np.maximum(np.asarray(miss, float)[o], 1))
    r = np.array([float(np.exp(np.interp(g, x, y))) if x.min() <= g <= x.max() else np.nan for g in G])
    if extrap and len(x) >= 2:
        for j, g in enumerate(G):
            if np.isfinite(r[j]): continue
            i0, i1 = (0, 1) if g < x.min() else (len(x) - 2, len(x) - 1)
            if x[i1] > x[i0]: r[j] = float(np.exp(y[i0] + (y[i1] - y[i0]) * (g - x[i0]) / (x[i1] - x[i0])))
    return r

# ---------- per-contig data ----------
def read_fasta_lengths(path):
    L, cur, n = {}, None, 0
    for line in open(path):
        if line.startswith(">"):
            if cur is not None: L[cur] = n
            cur = line[1:].split()[0]; n = 0
        else: n += len(line.strip())
    if cur is not None: L[cur] = n
    return L

def find_contig_report(d, label):
    cr = os.path.join(d, "contigs_reports")
    if not os.path.isdir(cr): return None, None
    norm = lambda s: re.sub(r"[^0-9A-Za-z]", "_", s)
    for ext in (".stdout", ".mis_contigs.info"):
        p = os.path.join(cr, f"contigs_report_{label}{ext}")
        if os.path.exists(p): return p, ext
        for q in glob.glob(os.path.join(cr, f"contigs_report_*{ext}")):   # QUAST may sanitise the label in file names
            if norm(os.path.basename(q)[len("contigs_report_"):-len(ext)]) == norm(label): return q, ext
    return None, None

CONTIG_RX = re.compile(r"^\s*CONTIG:\s+(\S+)\s+\((\d+)\s*bp\)")
def parse_contig_report(path, ext):
    """-> (per-contig extensive misassembly counts, per-contig lengths from the CONTIG lines or {})"""
    mis, lens, cur = defaultdict(int), {}, None
    for line in open(path, errors="replace"):
        if ext == ".stdout":
            m = CONTIG_RX.match(line)
            if m: cur = m.group(1); lens[cur] = int(m.group(2)); continue
        else:   # .mis_contigs.info: a contig name on an unindented line, its misassembly lines below it
            s = line.strip()
            if s and not line[0].isspace() and "misassembly" not in s.lower() and " " not in s: cur = s.split()[0]; continue
        if cur is not None and "Extensive misassembly" in line: mis[cur] += 1
    return mis, lens

fasta_of = {}
for kv in a.fasta:
    if "=" not in kv: raise SystemExit(f"--fasta expects name=path, got {kv!r}")
    k, v = kv.split("=", 1); fasta_of[k] = v
if a.fasta_dir:
    for n in cols:
        if n in fasta_of: continue
        for ext in (".fa", ".fasta", ".fna"):
            p = os.path.join(a.fasta_dir, n + ext)
            if os.path.exists(p): fasta_of[n] = p; break
parents = set(read_fasta_lengths(a.parents)) if a.parents else None
def parent_of(name):
    if parents is None: return re.sub(r"_p\d+$", "", name)
    if name in parents: return name
    for pat in (r"_p\d+$", r"_\d+$"):
        s = re.sub(pat, "", name)
        if s in parents: return s
    return name

used = sorted(set(n for v in by.values() for _, n in v) | set(single))
unit_ix, data, missing, n_unmapped = {}, {}, [], defaultdict(int)
for n in used:
    p, ext = find_contig_report(cols[n]["dir"], n)
    if p is None: missing.append(f"{n} (no contigs_reports/contigs_report_{n}.stdout or .mis_contigs.info)"); continue
    mis, lens_q = parse_contig_report(p, ext)
    if n in fasta_of: lens = read_fasta_lengths(fasta_of[n]); src = "fasta"
    elif lens_q: lens = lens_q; src = "quast stdout"
    else: missing.append(f"{n} (no contig lengths: give --fasta {n}=path or --fasta-dir)"); continue
    names = [k for k, l in lens.items() if l >= a.min_contig]
    ln = np.array([lens[k] for k in names], np.int64); ms = np.array([mis.get(k, 0) for k in names], float)
    unk = sum(v for k, v in mis.items() if k not in lens or lens[k] < a.min_contig)
    if unk: print(f"WARNING: {n}: {unk} misassemblies on contigs missing from the length source ({src}); they are dropped", file=sys.stderr)
    u = []
    for k in names:
        pk = parent_of(k)
        if parents is not None and pk not in parents: n_unmapped[n] += 1
        u.append(unit_ix.setdefault(pk, len(unit_ix)))
    o = np.argsort(-ln, kind="stable")
    data[n] = {"len": ln[o], "mis": ms[o], "unit": np.array(u, np.int64)[o], "mis_offset": cols[n]["mis"] - ms.sum()}
    tot, cs = ln.sum(), np.cumsum(ln[o]); n50 = int(ln[o][np.searchsorted(cs, tot / 2)]) if len(ln) else 0
    flag = "" if abs(n50 - cols[n]["N50"]) <= 1 and ms.sum() == cols[n]["mis"] else "   <-- differs from report.tsv"
    print(f"{n}: {len(names):,} contigs >= {a.min_contig} bp ({src}), N50 {n50:,} (report {cols[n]['N50']:,.0f}), "
          f"misassemblies {ms.sum():,.0f} (report {cols[n]['mis']:,.0f}){flag}")
for n, k in n_unmapped.items(): print(f"WARNING: {n}: {k:,} contigs not mapped to a --parents contig; each is its own bootstrap unit", file=sys.stderr)
if missing:
    print("WARNING: no per-contig data for: " + "; ".join(missing) + ". Point estimates only (no CI) for these and for every method "
          "or comparison that uses them.", file=sys.stderr)

# ---------- bootstrap ----------
U = len(unit_ix); B = a.boot if (U and a.boot > 0) else 0
boot = {n: (np.full(B, np.nan), np.full(B, np.nan)) for n in data}   # replicate N50, misassemblies
if B:
    rng = np.random.default_rng(a.seed)
    prep = {}
    for n, d in data.items():   # only the longest pieces are needed for N50: precompute a prefix that covers 80% of the length
        cs = np.cumsum(d["len"]); k = int(np.searchsorted(cs, 0.8 * cs[-1])) + 1 if len(cs) else 0
        prep[n] = (np.bincount(d["unit"], weights=d["len"], minlength=U), np.bincount(d["unit"], weights=d["mis"], minlength=U), k)
    for b in range(B):
        w = np.bincount(rng.integers(0, U, U), minlength=U).astype(float)
        for n, d in data.items():
            ltot, mtot, k = prep[n]; total = w @ ltot
            wl = d["len"][:k] * w[d["unit"][:k]]; cs = np.cumsum(wl)
            if not len(cs) or cs[-1] < total / 2: wl = d["len"] * w[d["unit"]]; cs = np.cumsum(wl)
            i = int(np.searchsorted(cs, total / 2)); boot[n][0][b] = d["len"][min(i, len(cs) - 1)] if len(cs) else 0
            boot[n][1][b] = w @ mtot + d["mis_offset"]   # misassemblies not attributed to a contig (normally 0) are kept fixed
    print(f"bootstrap: {B} replicates over {U:,} contig units (seed {a.seed})")

def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5), len(x)) if len(x) else (np.nan, np.nan, 0)

# ---------- per-method curves ----------
point, reps = {}, {}
for m, v in by.items():
    labels = [n for _, n in v]
    point[m] = interp([cols[n]["N50"] for n in labels], [cols[n]["mis"] for n in labels])
    if B and all(n in data for n in labels):
        R = np.full((B, len(G)), np.nan); n_ext = 0
        for b in range(B):
            bx = [boot[n][0][b] for n in labels]
            R[b] = interp(bx, [boot[n][1][b] for n in labels], extrap=True); n_ext += int(((G < min(bx)) | (G > max(bx))).sum())
        R[:, ~np.isfinite(point[m])] = np.nan   # grid points outside the point estimate's range stay undefined
        reps[m] = R
        if n_ext: print(f"{m}: {n_ext} of {B * len(G)} replicate grid values were extrapolated from the end segment (replicate N50 range "
                        f"narrower than the grid)")
area = lambda M: np.log10(M).mean(axis=-1)   # nan if any grid point is outside the range

out = []
def row(kind, method, n50="", thr="", pt=np.nan, rep=None, note=""):
    lo, hi, nv = ci(rep) if rep is not None else (np.nan, np.nan, 0)
    out.append([kind, method, thr, n50, pt, lo, hi, nv, B if rep is not None else 0, note])
for m, v in by.items():
    R = reps.get(m)
    for t, n in v:
        c = cols[n]
        row("point_N50", m, thr=t, pt=c["N50"], rep=boot[n][0] if n in data and B else None)
        row("point_misassemblies", m, n50=c["N50"], thr=t, pt=c["mis"], rep=boot[n][1] if n in data and B else None)
    for j, g in enumerate(grid):
        row("interp_misassemblies", m, n50=g, pt=point[m][j], rep=R[:, j] if R is not None else None,
            note="" if np.isfinite(point[m][j]) else "outside the method's N50 range")
    pa = area(point[m])
    row("area_mean_log10_mis", m, pt=pa, rep=area(R) if R is not None else None,
        note="" if np.isfinite(pa) else "grid not inside the method's N50 range; area undefined")
for n in single:
    c = cols[n]
    row("point_N50", n, pt=c["N50"], rep=boot[n][0] if n in data and B else None, note="single assembly (no _t<thr> tag)")
    row("point_misassemblies", n, n50=c["N50"], pt=c["mis"], rep=boot[n][1] if n in data and B else None, note="single assembly")
for cmp in a.compare:
    A_, B_ = cmp.split(",")
    if A_ not in by or B_ not in by: print(f"WARNING: --compare {cmp}: unknown method (have {sorted(by)})", file=sys.stderr); continue
    RA, RB = reps.get(A_), reps.get(B_)
    paired = RA is not None and RB is not None
    row("diff_area", f"{A_}-{B_}", pt=area(point[A_]) - area(point[B_]), rep=(area(RA) - area(RB)) if paired else None,
        note="paired bootstrap" if paired else "no CI (per-contig data missing)")
    for j, g in enumerate(grid):
        row("diff_log10_mis", f"{A_}-{B_}", n50=g, pt=np.log10(point[A_][j]) - np.log10(point[B_][j]),
            rep=(np.log10(RA[:, j]) - np.log10(RB[:, j])) if paired else None)
        row("ratio_mis", f"{A_}/{B_}", n50=g, pt=point[A_][j] / point[B_][j], rep=(RA[:, j] / RB[:, j]) if paired else None)

with open(a.out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["kind", "method", "threshold", "N50", "point", "ci_lo", "ci_hi", "boot_valid", "boot", "note"])
    for r in out: w.writerow([("" if isinstance(x, float) and np.isnan(x) else (f"{x:.6g}" if isinstance(x, float) else x)) for x in r])
print(f"\nmisassemblies interpolated at matched N50 (point [95% CI]; '-' = outside the method's range):")
for m in by:
    R = reps.get(m)
    cells = []
    for j, g in enumerate(grid):
        if not np.isfinite(point[m][j]): cells.append(f"{g}: -"); continue
        lo, hi, _ = ci(R[:, j]) if R is not None else (np.nan, np.nan, 0)
        cells.append(f"{g}: {point[m][j]:.0f}" + (f" [{lo:.0f},{hi:.0f}]" if np.isfinite(lo) else ""))
    pa = area(point[m]); lo, hi, nv = ci(area(R)) if R is not None else (np.nan, np.nan, 0)
    print(f"{m:<10} area {pa:.4f}" + (f" [{lo:.4f},{hi:.4f}] ({nv}/{B} valid)" if np.isfinite(lo) else "") + " | " + "  ".join(cells))
for r in out:
    if r[0] == "diff_area":
        print(f"diff area {r[1]}: {r[4]:.4f}" + (f" [{r[5]:.4f},{r[6]:.4f}]" if np.isfinite(r[5]) else " (no CI)") + f"  {r[9]}")
print(f"wrote {a.out}")
