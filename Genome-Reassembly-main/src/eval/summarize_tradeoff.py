"""
summarize_tradeoff.py

Read tradeoff/quast/report.tsv and tradeoff/joins.csv (from run_tradeoff.sh) and print / save
one table, plus a figure (misassemblies vs N50) if matplotlib is available.

Usage: python summarize_tradeoff.py [--dir tradeoff]
"""
import argparse
import csv
import os


def read_report(path):
    rows = list(csv.reader(open(path), delimiter="\t"))
    names = rows[0][1:]
    return {r[0]: dict(zip(names, r[1:])) for r in rows[1:]}, names


def num(x):
    try:
        return float(x.replace(",", ""))
    except Exception:
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="tradeoff")
    ap.add_argument("--label", default="model (GraphSAGE)", help="legend text for the model curve, e.g. \"model (MLP, no graph)\"")
    args = ap.parse_args()
    rep, names = read_report(os.path.join(args.dir, "quast", "report.tsv"))
    extra_rep = os.path.join(args.dir, "quast_combo", "report.tsv")   # from run_combos.sh, if present
    if os.path.exists(extra_rep):
        rep2, names2 = read_report(extra_rep)
        for metric, vals in rep2.items():
            rep.setdefault(metric, {}).update(vals)
        names = names + names2
    joins = {r["name"]: r for r in csv.DictReader(open(os.path.join(args.dir, "joins.csv")))}

    out = []
    for n in names:
        j = joins.get(n, {})
        mis, nj = num(rep["# misassemblies"][n]), num(j.get("joins", "nan"))
        out.append({"assembly": n, "blocked": j.get("blocked", ""), "joins": j.get("joins", ""),
                    "misassemblies": int(mis), "mis_per_1000_joins": round(1000 * mis / nj, 2),
                    "N50": int(num(rep["N50"][n])), "NGA50": int(num(rep["NGA50"][n])),
                    "largest": int(num(rep["Largest contig"][n])),
                    "contigs>=5kb": int(num(rep["# contigs (>= 5000 bp)"][n])),
                    "genome_frac_%": num(rep["Genome fraction (%)"][n])})
    out.sort(key=lambda r: (r["assembly"].split("_")[0] != "greedy", r["assembly"].split("_t")[-1], r["assembly"]))
    cols = list(out[0])
    print("\t".join(cols))
    for r in out:
        print("\t".join(str(r[c]) for c in cols))
    with open(os.path.join(args.dir, "tradeoff_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed: table only)")
        return
    fig, ax = plt.subplots(figsize=(6.5, 5))
    style = {"pred": ("o-", "tab:blue", args.label), "cov": ("s--", "tab:orange", "coverage, same #blocked"),
             "random": ("^:", "tab:gray", "random, same #blocked")}
    for m, (fmt, col, lab) in style.items():
        pts = sorted([(r["N50"], r["misassemblies"]) for r in out if r["assembly"].startswith(m + "_")])
        if pts:
            ax.plot(*zip(*pts), fmt, color=col, label=lab)
    extra = {"predh": ("o-", "tab:cyan", "model + mutual-best/ratio rules"),
             "randomh": ("^-", "tab:olive", "random + mutual-best/ratio rules"),
             "covratio": ("v-", "tab:red", "coverage-ratio rule (no model)"),
             "heuristic": ("P-", "tab:purple", "mutual-best + coverage-ratio (no model)")}
    for m, (fmt, col, lab) in extra.items():
        pts = sorted([(r["N50"], r["misassemblies"]) for r in out if r["assembly"].startswith(m + "_")])
        if pts:
            ax.plot(*zip(*pts), fmt, color=col, label=lab)
    mu = [r for r in out if r["assembly"].startswith("mutual_")]
    if mu:
        ax.plot(mu[0]["N50"], mu[0]["misassemblies"], "X", color="tab:brown", ms=9, label="mutual-best only (no model)")
    g = [r for r in out if r["assembly"] == "greedy"]
    if g:
        ax.plot(g[0]["N50"], g[0]["misassemblies"], "k*", ms=12, label="greedy (no repeat info)")
    ax.set_xlabel("N50 (bp, contigs >= 100 bp)  -> more contiguous")
    ax.set_ylabel("misassemblies (QUAST)  -> worse")
    ax.set_yscale("log")
    ax.set_title("Repeat-aware walking: errors vs contiguity")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.dir, "tradeoff.png"), dpi=150)
    print("saved", os.path.join(args.dir, "tradeoff.png"))


if __name__ == "__main__":
    main()
