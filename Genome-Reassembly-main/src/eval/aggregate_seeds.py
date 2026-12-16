"""aggregate_seeds.py -- mean/std over seeds of randomh_tXX (misassemblies, N50) next to predh_tXX.
Usage: python aggregate_seeds.py --dir tradeoff_v2"""
import argparse, csv, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="tradeoff"); a = ap.parse_args()
def rd(p):
    r = list(csv.reader(open(p), delimiter="\t")); n = r[0][1:]
    return {x[0]: dict(zip(n, x[1:])) for x in r[1:]}
num = lambda x: float(x.replace(",", ""))
rep = rd(os.path.join(a.dir, "seeds/quast/report.tsv"))
main = rd(os.path.join(a.dir, "quast_combo/report.tsv"))
by = {}
for r in csv.DictReader(open(os.path.join(a.dir, "seeds/joins_seeds.csv"))):
    by.setdefault(r["threshold"], []).append(r["name"])
rows = [["threshold", "n_seeds", "randomh_mis_mean", "randomh_mis_std", "randomh_N50_mean", "predh_mis", "predh_N50"]]
for t, names in sorted(by.items()):
    m = np.array([num(rep["# misassemblies"][n]) for n in names]); n50 = np.array([num(rep["N50"][n]) for n in names])
    p = f"predh_t{t}"
    rows.append([t, len(names), f"{m.mean():.0f}", f"{m.std(ddof=1):.0f}", f"{n50.mean():.0f}",
                 main["# misassemblies"][p], main["N50"][p]])
for r in rows: print("\t".join(map(str, r)))
csv.writer(open(os.path.join(a.dir, "seeds_summary.csv"), "w")).writerows(rows)
