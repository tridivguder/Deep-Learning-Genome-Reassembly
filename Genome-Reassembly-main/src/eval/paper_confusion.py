"""
paper_confusion.py -- confusion matrices and the extended metric table for the paper, from the *_table.csv files that
full_metrics.py wrote (they contain TN, FP, FN, TP at threshold 0.5; positive class = repeat).

Per input table it writes:
  <out>_confusion.png   one 2x2 confusion matrix per model (rows = true class, columns = predicted class);
                        each cell shows the count and the row-normalised percentage
  <out>_extended.csv    accuracy, balanced accuracy, precision, recall (sensitivity), specificity, NPV, F1,
                        FPR, FNR, Cohen's kappa, MCC, AUROC, AUPRC, counts
  <out>_extended.md     the same as a markdown table for pasting

Usage:
  python paper_confusion.py --tables metrics_fixed_21x_table.csv --out paper_fixed_21x --title "21x, fixed test split"
  (repeat for each table; matplotlib needed)
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--tables", nargs="+", required=True, help="one or more metrics tables (same graph/split); rows are concatenated")
ap.add_argument("--out", required=True)
ap.add_argument("--title", default="")
a = ap.parse_args()

T = pd.concat([pd.read_csv(t) for t in a.tables], ignore_index=True)
rows = []
for _, r in T.iterrows():
    tn, fp, fn, tp = (float(r[c]) for c in ("TN", "FP", "FN", "TP"))
    n = tn + fp + fn + tp
    acc = (tn + tp) / n
    pe = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / n ** 2
    rows.append({"model": r["model"], "n": int(n), "accuracy": acc,
                 "balanced_acc": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
                 "precision_repeat": tp / (tp + fp), "recall_repeat (sensitivity)": tp / (tp + fn),
                 "specificity (unique recall)": tn / (tn + fp), "NPV (unique precision)": tn / (tn + fn),
                 "F1_repeat": r["repeat_F1"], "F1_unique": r["unique_F1"], "FPR": fp / (fp + tn), "FNR": fn / (fn + tp),
                 "kappa": (acc - pe) / (1 - pe), "MCC": r["MCC"], "AUROC": r["AUROC"], "AUPRC_repeat": r["AUPRC_repeat"],
                 "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)})
E = pd.DataFrame(rows)
E.round(4).to_csv(a.out + "_extended.csv", index=False)
cols = [c for c in E.columns if c not in ("TN", "FP", "FN", "TP", "n")]
md = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
for _, r in E.iterrows():
    md += "| " + " | ".join(r[c] if c == "model" else f"{r[c]:.3f}" for c in cols) + " |\n"
open(a.out + "_extended.md", "w").write(md)
print(md)

k = len(E)
fig, axes = plt.subplots(1, k, figsize=(3.6 * k, 3.9), squeeze=False)
for ax, (_, r) in zip(axes[0], E.iterrows()):
    cm = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]], dtype=float)
    pct = cm / cm.sum(1, keepdims=True)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(cm[i, j]):,}\n({100 * pct[i, j]:.1f}%)", ha="center", va="center", fontsize=9,
                    color="white" if pct[i, j] > 0.55 else "black")
    ax.set_xticks([0, 1], ["unique", "repeat"])
    ax.set_yticks([0, 1], ["unique", "repeat"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{r['model']}\nMCC {r['MCC']:.3f}", fontsize=10)
if a.title:
    fig.suptitle(a.title, fontsize=11)
fig.tight_layout()
fig.savefig(a.out + "_confusion.png", dpi=200)
print("saved", a.out + "_confusion.png", a.out + "_extended.csv", a.out + "_extended.md")
