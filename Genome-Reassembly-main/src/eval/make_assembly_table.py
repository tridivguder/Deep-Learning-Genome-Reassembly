"""
make_assembly_table.py -- one clean assembly table (21x) for the paper, built from the QUAST report.tsv files already made.

Each --report is NAME=path/to/report.tsv. Rows are picked as NAME:assembly. QUAST results of an assembly do not depend on
the other assemblies scored in the same run, so reports from different runs can be combined.
Columns: misassemblies, misassemblies per Mb of aligned assembly, N50, NGA50, genome fraction, largest contig,
contigs, duplication ratio, mismatches and indels per 100 kb, reduction of misassemblies vs greedy.

Usage:
  python make_assembly_table.py --report v2=tradeoff_v2/quast/report.tsv v2c=tradeoff_v2/quast_combo/report.tsv \
      combo=combo_21x/quast/report.tsv edge=edge_21x/quast/report.tsv cnn=colab_results_assembly_cnn_report.tsv --out paper_assembly
Rows whose report is not given are skipped with a note.
"""
import argparse
import csv
import pandas as pd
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

ROWS = [  # (key, label, group)
    ("v2:greedy", "Greedy walk (no repeat information)", "Baselines"),
    ("v2:mutual_t0", "Mutual-best neighbour only", "Baselines"),
    ("v2:covratio_t2", "Coverage-ratio rule only (ratio 2)", "Baselines"),
    ("v2:heuristic_t2", "Rules: mutual-best + coverage ratio 2", "Baselines"),
    ("v2:random_t05", "Random blocking, same budget as model thr 0.5", "Controls"),
    ("v2:cov_t05", "Coverage blocking, same budget as model thr 0.5", "Controls"),
    ("v2c:randomh_t05", "Random blocking + rules, same budget", "Controls"),
    ("v2:pred_t05", "GraphSAGE node blocking, thr 0.5", "Model alone"),
    ("v2:pred_t09", "GraphSAGE node blocking, thr 0.9", "Model alone"),
    ("v2c:predh_t05", "GraphSAGE blocking + rules, thr 0.5", "Model + rules"),
    ("v2c:predh_t09", "GraphSAGE blocking + rules, thr 0.9", "Model + rules"),
    ("edge:edge_t09", "Learned join veto only (thr 0.9)", "Learned join veto"),
    ("edge:edgeh_t09", "Learned join veto + rules", "Learned join veto"),
    ("combo:predeh_t05", "GraphSAGE blocking + join veto + rules, thr 0.5", "Model + veto + rules"),
    ("combo:predeh_t07", "GraphSAGE blocking + join veto + rules, thr 0.7", "Model + veto + rules"),
    ("combo:predeh_t09", "GraphSAGE blocking + join veto + rules, thr 0.9", "Model + veto + rules"),
    ("cnn:pred_t05", "GraphSAGE+CNN blocking, thr 0.5", "CNN-stacked model"),
    ("cnn:predh_t05", "GraphSAGE+CNN blocking + rules, thr 0.5", "CNN-stacked model"),
    ("cnn:predeh_t05", "GraphSAGE+CNN blocking + veto + rules, thr 0.5", "CNN-stacked model"),
    ("cnn:predeh_t09", "GraphSAGE+CNN blocking + veto + rules, thr 0.9", "CNN-stacked model"),
]
ap = argparse.ArgumentParser()
ap.add_argument("--report", nargs="+", required=True)
ap.add_argument("--out", default="paper_assembly")
ap.add_argument("--set", choices=["21x", "42x"], default="21x", help="which row list to use (42x: one report named a=..., built by run_42x_assembly.sh)")
a = ap.parse_args()
ROWS_42X = [
    ("a:greedy", "Greedy walk (no repeat information)", "Baselines"),
    ("a:mutual", "Mutual-best neighbour only", "Baselines"),
    ("a:rules", "Rules: mutual-best + coverage ratio 2", "Baselines"),
    ("a:sup0", "Greedy walk + read-support filter", "Baselines + read support"),
    ("a:rules_sup0", "Rules + read-support filter", "Baselines + read support"),
    ("a:pred_t05", "GraphSAGE node blocking, thr 0.5", "Model alone"),
    ("a:predh_t05", "GraphSAGE blocking + rules, thr 0.5", "Model + rules"),
    ("a:predh_t07", "GraphSAGE blocking + rules, thr 0.7", "Model + rules"),
    ("a:predh_t09", "GraphSAGE blocking + rules, thr 0.9", "Model + rules"),
    ("a:predhs_t05", "GraphSAGE blocking + rules + support, thr 0.5", "Model + rules + read support"),
    ("a:predhs_t07", "GraphSAGE blocking + rules + support, thr 0.7", "Model + rules + read support"),
    ("a:predhs_t09", "GraphSAGE blocking + rules + support, thr 0.9", "Model + rules + read support"),
]
if a.set == "42x":
    ROWS = ROWS_42X
GREEDY = "a:greedy" if a.set == "42x" else "v2:greedy"
_qt = _common("quast_tsv")
rep = {}
for item in a.report:
    name, path = item.split("=", 1)
    if _qt is not None:
        _qt.by_assembly(path, name, into=rep)
        continue
    r = list(csv.reader(open(path), delimiter="\t"))   # local copy (same output; tests/test_common.py)
    cols = r[0][1:]
    for j, c in enumerate(cols):
        rep[f"{name}:{c}"] = {row[0]: row[1 + j] for row in r[1:]}
num = lambda s: float(str(s).replace(",", ""))
greedy = num(rep[GREEDY]["# misassemblies"]) if GREEDY in rep else None
out, skipped = [], []
for key, label, group in ROWS:
    if key not in rep:
        skipped.append(key)
        continue
    d = rep[key]
    mis = num(d["# misassemblies"])
    aligned = num(d["Total aligned length"])
    out.append({"group": group, "method": label, "misassemblies": int(mis),
                "mis_per_Mb": round(1e6 * mis / aligned, 2), "N50": int(num(d["N50"])), "NGA50": int(num(d["NGA50"])),
                "genome_frac_%": round(num(d["Genome fraction (%)"]), 2), "largest_contig": int(num(d["Largest contig"])),
                "contigs": int(num(d["# contigs"])), "dup_ratio": num(d["Duplication ratio"]),
                "mismatches_per_100kb": num(d["# mismatches per 100 kbp"]), "indels_per_100kb": num(d["# indels per 100 kbp"]),
                "vs_greedy_%": round(100 * (mis - greedy) / greedy, 1) if greedy else ""})
T = pd.DataFrame(out)
T.to_csv(a.out + ".csv", index=False)
cols = [c for c in T.columns if c != "group"]
md = ""
for g, sub in T.groupby("group", sort=False):
    md += f"\n**{g}**\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in sub.iterrows():
        md += "| " + " | ".join(str(r[c]) for c in cols) + " |\n"
open(a.out + ".md", "w").write(md)
print(md)
if skipped:
    print("skipped (report not given or assembly missing):", ", ".join(skipped))
print("saved", a.out + ".csv", a.out + ".md")
