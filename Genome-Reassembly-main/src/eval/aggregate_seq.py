"""
aggregate_seq.py

Summarise the output of seq_composition_and_breakdown.py (seq_results/) across seeds:
  1. mean +/- std of MCC / AUROC at threshold 0.5 and at the validation-tuned threshold
  2. the gain of GraphSAGE over the MLP (same features, same seed) = effect of the graph
  3. per-group accuracy (label source and repeat class), mean over seeds

Usage
  python aggregate_seq.py                     # reads seq_results/
  python aggregate_seq.py --results-dir seq_results --out seq_table.csv

Needs: pandas
"""
import argparse
import glob
import json
import os

import pandas as pd

ORDER = ["mlp_seq", "sage_seq", "mlp_all", "sage_all"]


def pm(s):
    return f"{s.mean():.3f} +/- {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="seq_results")
    ap.add_argument("--out", default="seq_table.csv")
    args = ap.parse_args()

    rows = []
    for p in sorted(glob.glob(os.path.join(args.results_dir, "*.json"))):
        with open(p) as f:
            r = json.load(f)
        rows.append({"graph": r["graph"], "config": r["config"], "seed": r["seed"],
                     "MCC_0.5": r["test_at_0.5"]["MCC"], "AUROC": r["test_at_0.5"]["AUROC"],
                     "MCC_tuned": r["test_at_tuned"]["MCC"], "thr": r["tuned_thr"]})
    if not rows:
        raise SystemExit("no JSON files in " + args.results_dir)
    df = pd.DataFrame(rows)
    print(f"Runs: {len(df)}")
    print(df.groupby(["graph", "config"]).seed.apply(lambda s: ",".join(map(str, sorted(s)))).to_string())

    table = []
    for (g, c), part in df.groupby(["graph", "config"]):
        table.append({"graph": g, "config": c, "n_seeds": len(part), "MCC@0.5": pm(part["MCC_0.5"]),
                      "AUROC": pm(part["AUROC"]), "MCC@tuned": pm(part["MCC_tuned"]),
                      "tuned_thr": f"{part.thr.mean():.2f}", "_o": ORDER.index(c) if c in ORDER else 9})
    t = pd.DataFrame(table).sort_values(["graph", "_o"]).drop(columns="_o")
    pd.set_option("display.width", 220)
    print("\nTest split, mean +/- std over seeds:\n")
    print(t.to_string(index=False))
    t.to_csv(args.out, index=False)

    # effect of the graph: sage minus mlp, same feature set and seed
    gains = []
    for fs in ("seq", "all"):
        a = df[df.config == f"mlp_{fs}"].set_index(["graph", "seed"])
        b = df[df.config == f"sage_{fs}"].set_index(["graph", "seed"])
        j = b.join(a, lsuffix="_sage", rsuffix="_mlp", how="inner")
        for g, part in j.groupby(level="graph"):
            d = part["MCC_0.5_sage"] - part["MCC_0.5_mlp"]
            gains.append({"graph": g, "features": fs, "n": len(d),
                          "MCC gain of GraphSAGE over MLP": pm(d)})
    if gains:
        print("\nEffect of the graph (GraphSAGE minus MLP, same features and seed):\n")
        print(pd.DataFrame(gains).to_string(index=False))

    # per-group accuracy averaged over seeds
    parts = []
    for p in sorted(glob.glob(os.path.join(args.results_dir, "*_breakdown.csv"))):
        b = pd.read_csv(p)
        name = os.path.basename(p)[:-len("_breakdown.csv")]
        graph, cfg, seed = name.rsplit("_", 3)[0], "_".join(name.split("_")[-3:-1]), name.split("seed")[-1]
        b["config"], b["seed"] = cfg, seed
        parts.append(b)
    if parts:
        bd = pd.concat(parts)
        bd = bd[bd.level.isin(["label_source", "repeat_class"])]
        piv = bd.groupby(["level", "group", "config"]).agg(n=("n", "mean"), acc=("frac_correct", "mean")) \
                .reset_index().pivot_table(index=["level", "group", "n"], columns="config", values="acc")
        cols = [c for c in ORDER if c in piv.columns]
        print("\nFraction of test nodes classified correctly (threshold 0.5), mean over seeds:\n")
        print(piv[cols].round(3).reset_index().to_string(index=False))
        piv[cols].round(3).reset_index().to_csv(args.out.replace(".csv", "_breakdown.csv"), index=False)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
