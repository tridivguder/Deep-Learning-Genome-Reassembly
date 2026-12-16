"""
analyze_scaling.py

Turn bench_results.csv (from run_benchmark.sh) into the numbers and figures for
the report: speedup, efficiency, an Amdahl's-law fit of the serial fraction,
load imbalance, and a time breakdown. Also checks that every run produced the
same k-mer counts (same checksum), which proves the parallel versions are correct.

Usage
  python analyze_scaling.py                       # reads bench_results.csv (+ kmc_times.csv)
  python analyze_scaling.py --results bench_results.csv --out-prefix scaling

Needs: pandas, numpy; matplotlib for the figures (skipped if missing).
"""
import argparse
import os

import numpy as np
import pandas as pd


def amdahl_fit(threads, speedup):
    """Least-squares serial fraction f for S(p) = 1 / (f + (1 - f) / p)."""
    p = np.asarray(threads, dtype=float)
    s = np.asarray(speedup, dtype=float)
    best_f, best_err = 0.0, float("inf")
    for f in np.linspace(0, 1, 10001):
        err = np.sum((1.0 / (f + (1 - f) / p) - s) ** 2)
        if err < best_err:
            best_f, best_err = f, err
    return best_f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="bench_results.csv")
    ap.add_argument("--kmc", default="kmc_times.csv")
    ap.add_argument("--out-prefix", default="scaling")
    args = ap.parse_args()

    df = pd.read_csv(args.results, dtype={"checksum": str})
    if df.empty:
        raise SystemExit("no rows in " + args.results)

    # ---- correctness: all runs must agree ----
    n_chk = df["checksum"].nunique()
    n_dist = df["distinct"].nunique()
    print(f"Runs: {len(df)}   distinct checksums: {n_chk}   distinct k-mer totals: {df['distinct'].nunique()}")
    if n_chk == 1 and n_dist == 1:
        print("CORRECTNESS: all strategies and thread counts produced identical k-mer counts.")
    else:
        print("WARNING: runs disagree -- the results are NOT valid. Investigate before reporting.")

    df["label"] = np.where(df.strategy.isin(["shared", "private"]),
                           df.strategy + "-" + df.schedule, df.strategy)
    num = ["t_init", "t_read", "t_count", "t_final", "t_total", "imbalance", "mkmers_per_s"]
    med = df.groupby(["label", "threads"])[num].median().reset_index()
    spread = df.groupby(["label", "threads"])["t_total"].agg(["min", "max", "count"]).reset_index()
    med = med.merge(spread, on=["label", "threads"])

    serial = med[med.label == "serial"]
    if serial.empty:
        raise SystemExit("no serial runs found: the speedups need the serial baseline")
    t_ser = float(serial.t_total.iloc[0])
    tc_ser = float(serial.t_count.iloc[0])
    f_read = float(serial.t_read.iloc[0] / serial.t_total.iloc[0])
    print(f"\nSerial baseline: total {t_ser:.2f}s (read {serial.t_read.iloc[0]:.2f}s = "
          f"{f_read * 100:.0f}% of the run is serial file parsing)")

    rows = []
    for label, g in med[med.label != "serial"].groupby("label"):
        g = g.sort_values("threads")
        t1 = float(g[g.threads == g.threads.min()].t_total.iloc[0])
        p1 = int(g.threads.min())
        for _, r in g.iterrows():
            p = int(r.threads)
            rows.append({
                "strategy": label, "threads": p,
                "t_total_s": r.t_total, "t_count_s": r.t_count,
                "speedup_vs_serial": t_ser / r.t_total,
                "speedup_vs_own_1thr": t1 / r.t_total,
                "efficiency": (t_ser / r.t_total) / p,
                "count_phase_speedup": tc_ser / r.t_count,
                "load_imbalance": r.imbalance,
                "Mkmers_per_s": r.mkmers_per_s,
                "runs": int(r["count"]),
                "t_total_min": r["min"], "t_total_max": r["max"],
            })
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\nSummary (median over repeats):\n")
    print(out[["strategy", "threads", "t_total_s", "speedup_vs_serial", "efficiency",
               "count_phase_speedup", "load_imbalance", "Mkmers_per_s", "runs"]]
          .round(3).to_string(index=False))

    print("\nAmdahl's law: serial fraction f fitted on the speedup relative to each strategy's own 1-thread run")
    fits = {}
    for label, g in out.groupby("strategy"):
        g = g.sort_values("threads")
        if g.threads.nunique() < 3:
            continue
        f = amdahl_fit(g.threads, g.speedup_vs_own_1thr)
        fits[label] = f
        print(f"  {label:20s} f = {f:.3f}  -> predicted maximum speedup 1/f = "
              f"{(1 / f if f > 0 else float('inf')):.1f}x")
    print(f"  (measured serial file-parsing fraction in the serial run: {f_read:.3f})")

    out.to_csv(args.out_prefix + "_summary.csv", index=False)
    print(f"\nSaved {args.out_prefix}_summary.csv")

    kmc = None
    if os.path.exists(args.kmc):
        k = pd.read_csv(args.kmc).groupby("threads").seconds.median()
        kmc = k
        print("\nKMC reference (specialised tool, reads from disk, writes its database):")
        kt = pd.DataFrame({"median_seconds": k, "speedup_vs_own_1thr": k.iloc[0] / k})
        print(kt.round(2).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the figures (pip install matplotlib)")
        return

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    labels = sorted(out.strategy.unique())
    maxp = int(out.threads.max())
    px = np.arange(1, maxp + 1)

    a = ax[0, 0]
    a.plot(px, px, "k--", lw=1, label="ideal")
    for lab in labels:
        g = out[out.strategy == lab].sort_values("threads")
        a.plot(g.threads, g.speedup_vs_serial, marker="o", label=lab)
    if kmc is not None:
        a.plot(kmc.index, kmc.iloc[0] / kmc.values, marker="s", ls=":", color="gray", label="KMC (vs own 1 thread)")
    a.set_xlabel("threads"); a.set_ylabel("speedup over the serial program")
    a.set_title("Strong scaling"); a.legend(fontsize=7); a.grid(alpha=.3)

    a = ax[0, 1]
    for lab in labels:
        g = out[out.strategy == lab].sort_values("threads")
        a.plot(g.threads, g.efficiency, marker="o", label=lab)
    a.axhline(1.0, color="k", ls="--", lw=1)
    a.set_xlabel("threads"); a.set_ylabel("parallel efficiency (speedup / threads)")
    a.set_title("Efficiency"); a.set_ylim(0, 1.15); a.grid(alpha=.3)

    a = ax[1, 0]
    best = max(labels, key=lambda l: out[(out.strategy == l)].speedup_vs_serial.max())
    g = med[med.label == best].sort_values("threads")
    bottom = np.zeros(len(g))
    for col, name in [("t_init", "allocation"), ("t_read", "read + parse (serial)"),
                      ("t_count", "counting (parallel)"), ("t_final", "summarise")]:
        a.bar(g.threads.astype(str), g[col], bottom=bottom, label=name)
        bottom += g[col].values
    a.set_xlabel("threads"); a.set_ylabel("seconds")
    a.set_title(f"Time breakdown: {best}"); a.legend(fontsize=8)

    a = ax[1, 1]
    for lab in labels:
        g = out[out.strategy == lab].sort_values("threads")
        a.plot(g.threads, g.load_imbalance, marker="o", label=lab)
    a.axhline(1.0, color="k", ls="--", lw=1)
    a.set_xlabel("threads"); a.set_ylabel("max / mean thread busy time")
    a.set_title("Load imbalance (1.0 = perfect)"); a.grid(alpha=.3)

    fig.tight_layout()
    fig.savefig(args.out_prefix + "_figures.png", dpi=150)
    print(f"Saved {args.out_prefix}_figures.png")


if __name__ == "__main__":
    main()
