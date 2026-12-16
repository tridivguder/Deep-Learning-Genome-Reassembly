"""errors_by_length.py -- M7 / B5: misassemblies binned by the length of the contig that carries them (<1 kb, 1-5 kb, >=5 kb by default).

No new runs: per-contig extensive misassemblies are read from QUAST's contigs_reports (contigs_report_<label>.stdout, else
.mis_contigs.info) with the parser of src/eval/frontier.py (its functions are loaded from that file, not copied), and contig lengths
from the assembly FASTAs (--fasta-dir / --fasta) or the CONTIG lines of the .stdout. Contigs < --min-contig (QUAST 100) are dropped.
Per assembly (QUAST column) and bin: contigs, total length, misassemblies, misassemblies per Mb, share of the assembly's misassemblies;
a total row is checked against report.tsv's '# misassemblies' (a difference is flagged).
usage: python errors_by_length.py --report assembly_break_ml2/quast/report.tsv [--report other/report.tsv] [--fasta-dir dir] \
         [--bins 1000,5000] --out errors_by_length.csv
"""
import argparse, ast, csv, glob, os, re, sys
from collections import defaultdict
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
def load_defs(path, names):
    tree = ast.parse(open(path, encoding="utf-8").read()); body = []
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in names: body.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets): body.append(n)
    ns = {"np": np, "re": re, "os": os, "glob": glob, "defaultdict": defaultdict}
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns); return ns
FR = os.path.join(HERE, "frontier.py")
if not os.path.exists(FR): FR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "frontier.py")
_f = load_defs(FR, {"CONTIG_RX", "find_contig_report", "parse_contig_report", "read_fasta_lengths"})
find_contig_report, parse_contig_report, read_fasta_lengths = _f["find_contig_report"], _f["parse_contig_report"], _f["read_fasta_lengths"]

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--report", action="append", required=True, help="QUAST report.tsv (repeatable)")
ap.add_argument("--fasta", nargs="*", default=[], help="name=path pairs (contig lengths of QUAST column name)")
ap.add_argument("--fasta-dir", default="", help="directory with <label>.fa/.fasta/.fna per QUAST column")
ap.add_argument("--bins", default="1000,5000", help="comma list of bin edges in bp (default 1000,5000 -> <1kb, 1-5kb, >=5kb)")
ap.add_argument("--min-contig", type=int, default=100)
ap.add_argument("--assemblies", default="", help="comma list of QUAST columns to keep (default all)")
ap.add_argument("--out", default="errors_by_length.csv")
a = ap.parse_args()
edges = sorted(int(x) for x in a.bins.split(",") if x.strip())
def lab(lo, hi):
    f = lambda v: f"{v // 1000}kb" if v % 1000 == 0 else f"{v}bp"
    return f"<{f(hi)}" if lo is None else (f">={f(lo)}" if hi is None else f"{f(lo)}-{f(hi)}")
bins = [(None, edges[0])] + list(zip(edges[:-1], edges[1:])) + [(edges[-1], None)]
keep = set(x for x in a.assemblies.split(",") if x)
fasta_of = dict(kv.split("=", 1) for kv in a.fasta)
num = lambda s: float(str(s).replace(",", ""))
rows, problems = [], []
for rp in a.report:
    r = list(csv.reader(open(rp), delimiter="\t")); names = r[0][1:]; rep = {x[0]: dict(zip(names, x[1:])) for x in r[1:]}
    d = os.path.dirname(os.path.abspath(rp))
    for n in names:
        if keep and n not in keep: continue
        p, ext = find_contig_report(d, n)
        if p is None: problems.append(f"{n} ({rp}): no contigs_reports/contigs_report_{n}.stdout or .mis_contigs.info"); continue
        mis, lens_q = parse_contig_report(p, ext)
        fp = fasta_of.get(n) or next((os.path.join(a.fasta_dir, n + e) for e in (".fa", ".fasta", ".fna")
                                      if a.fasta_dir and os.path.exists(os.path.join(a.fasta_dir, n + e))), None)
        if fp: lens, src = read_fasta_lengths(fp), "fasta"
        elif lens_q: lens, src = lens_q, "quast stdout"
        else: problems.append(f"{n}: no contig lengths (give --fasta-dir or --fasta {n}=path)"); continue
        L = np.array([l for k, l in lens.items() if l >= a.min_contig], np.int64)
        M = np.array([mis.get(k, 0) for k, l in lens.items() if l >= a.min_contig], float)
        unk = sum(v for k, v in mis.items() if k not in lens or lens[k] < a.min_contig)
        tot_rep = num(rep["# misassemblies"][n]); tot = M.sum()
        flag = "" if tot == tot_rep and not unk else f"per-contig total {tot:.0f} (+{unk} unattributed) vs report {tot_rep:.0f}"
        if flag: problems.append(f"{n}: {flag}")
        for lo, hi in bins:
            m = np.ones(len(L), bool)
            if lo is not None: m &= L >= lo
            if hi is not None: m &= L < hi
            rows.append({"assembly": n, "report": rp, "bin": lab(lo, hi), "n_contigs": int(m.sum()), "total_len": int(L[m].sum()),
                         "misassemblies": int(M[m].sum()), "mis_per_Mb": M[m].sum() / max(L[m].sum(), 1) * 1e6,
                         "share_of_mis": M[m].sum() / tot if tot else np.nan, "len_source": src})
        rows.append({"assembly": n, "report": rp, "bin": "total", "n_contigs": len(L), "total_len": int(L.sum()), "misassemblies": int(tot),
                     "mis_per_Mb": tot / max(L.sum(), 1) * 1e6, "share_of_mis": 1.0 if tot else np.nan, "len_source": src,
                     "report_misassemblies": tot_rep, "unattributed": unk})
D = pd.DataFrame(rows)
if len(D):
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); D.to_csv(a.out, index=False, float_format="%.4f")
    W = D[D.bin != "total"].pivot_table(index="assembly", columns="bin", values="misassemblies", aggfunc="sum", sort=False)
    W["total"] = D[D.bin == "total"].groupby("assembly", sort=False).misassemblies.sum()
    print("misassemblies by contig length (QUAST extensive misassemblies of the contig):"); print(W.to_string())
    print(f"wrote {a.out}")
for p in problems: print("WARNING: " + p, file=sys.stderr)
if not len(D): raise SystemExit("no assembly had per-contig data")
