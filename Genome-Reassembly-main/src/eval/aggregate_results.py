"""
aggregate_results.py

Collect the JSON files written by train_gnn.py and print (and save) a
mean +/- std table per graph and model across seeds, on the test split.

Usage
  python aggregate_results.py                      # reads gnn_results/
  python aggregate_results.py --results-dir gnn_results --out results_table.csv

Needs: pandas
"""
import argparse
import glob
import json
import os

import pandas as pd

ORDER = {"mlp": 0, "gcn": 1, "sage": 2, "gat": 3}
COLS = ["MCC", "AUROC", "unique_P", "unique_R", "unique_F1",
        "repeat_P", "repeat_R", "repeat_F1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="gnn_results")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default="results_table.csv")
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.results_dir, "*.json"))):
        with open(path) as f:
            r = json.load(f)
        row = {"graph": r["graph"], "model": r["model"], "seed": r["seed"]}
        row.update({c: r[args.split][c] for c in COLS})
        rows.append(row)
    if not rows:
        raise SystemExit(f"No JSON files found in {args.results_dir}")
    df = pd.DataFrame(rows)

    print(f"Runs found: {len(df)}  (split = {args.split})")
    print("Seeds per graph/model:")
    print(df.groupby(["graph", "model"]).seed.apply(
        lambda s: ",".join(str(x) for x in sorted(s))).to_string())

    out = []
    for (g, m), part in df.groupby(["graph", "model"]):
        row = {"graph": g, "model": m, "n_seeds": len(part)}
        for c in COLS:
            mean = part[c].mean()
            std = part[c].std(ddof=1) if len(part) > 1 else float("nan")
            row[c] = f"{mean:.3f} +/- {std:.3f}" if len(part) > 1 else f"{mean:.3f}"
        out.append(row)
    table = pd.DataFrame(out)
    table["_o"] = table.model.map(ORDER)
    table = table.sort_values(["graph", "_o"]).drop(columns="_o")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print("\nMean +/- std across seeds (std needs >= 2 seeds):\n")
    print(table[["graph", "model", "n_seeds", "MCC", "AUROC"]].to_string(index=False))
    print("\nPer-class detail:\n")
    print(table[["graph", "model", "unique_P", "unique_R", "repeat_P", "repeat_R"]]
          .to_string(index=False))

    # gain over the MLP on the same graph and seed (the effect of the graph)
    mlp = df[df.model == "mlp"].set_index(["graph", "seed"]).MCC
    gains = []
    for _, r in df[df.model != "mlp"].iterrows():
        key = (r.graph, r.seed)
        if key in mlp.index:
            gains.append({"graph": r.graph, "model": r.model, "gain": r.MCC - mlp[key]})
    if gains:
        g = pd.DataFrame(gains).groupby(["graph", "model"]).gain.agg(["mean", "count"])
        print("\nMCC gain over the MLP (same graph, same seed):\n")
        print(g.round(3).to_string())

    table.to_csv(args.out, index=False)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
