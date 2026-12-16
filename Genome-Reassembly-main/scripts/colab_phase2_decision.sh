#!/usr/bin/env bash
# colab_phase2_decision.sh -- Phase 2 / M1 + M2a on a Colab T4: GraphSAGE block CV at 42x and 21x with
#   --decision-weight {1,3,10} x --select-metric {mcc,decision_auroc} x seeds 0-2, --deterministic --resume,
# then aggregate_cv_seeds.py (MCC / AUROC / AUPRC / BalAcc mean +/- sd per setting) and decision_metrics.py
# (the same metrics on the walker's decision set D) on every output preds file.
#
# Setting (1, mcc) is the unchanged default recipe and keeps the default file names (<graph>_cv_base_seed<N>_preds.csv);
# every other setting gets a graph-tag suffix: <graph>_dw3_cv_base_seed0_preds.csv, <graph>_seldauroc_cv_base_...,
# <graph>_dw10_seldauroc_cv_base_... aggregate_cv_seeds.py therefore lists each setting as its own "graph" row.
# The decision set D needs the BCALM unitig FASTA of each graph (node id = unitig id), so upload those too.
#
# Colab (one cell each):
#   !pip -q install torch_geometric
#   from google.colab import drive; drive.mount('/content/drive')          # keep OUT on Drive so --resume survives
#   %cd /content/work            # holds graph_42x_cov70/, graph_21x/, work42/reads42.unitigs.fa, reads21.unitigs.fa
#   !OUT=/content/drive/MyDrive/cv_results_phase2 bash /content/Genome-Reassembly-main/scripts/colab_phase2_decision.sh
# A preempted session just reruns the same cell: every finished (setting, seed, fold) is skipped (checkpoints in $OUT/ckpt/).
#
# Env overrides: REPO (repo root; default = this script's parent), OUT (default cv_results_phase2; keep it separate from the
#   Phase 1 A3 folder, whose seeds 3-4 would otherwise enter the (1, mcc) row), SEEDS (default 0,1,2), WEIGHTS (default
#   "1 3 10"), SELECTS (default "mcc decision_auroc"), FEATURES (default base),
#   G42 / U42 (default graph_42x_cov70 / work42/reads42.unitigs.fa), G21 / U21 (default graph_21x / reads21.unitigs.fa),
#   DEPTHS (default "42 21").
# Outputs in $OUT: preds / summary per (setting, seed), logs/, phase2_decision_A3.{csv,md,_per_seed.csv},
#   decision_metrics_<graph>.csv (one row per preds file x subset), phase2_decision_D.csv / .md (D metrics mean +/- sd).
set -euo pipefail
REPO=${REPO:-"$(cd "$(dirname "$0")/.." && pwd)"}
OUT=${OUT:-cv_results_phase2}
SEEDS=${SEEDS:-0,1,2}
WEIGHTS=${WEIGHTS:-"1 3 10"}
SELECTS=${SELECTS:-"mcc decision_auroc"}
FEATURES=${FEATURES:-base}
G42=${G42:-graph_42x_cov70}; U42=${U42:-work42/reads42.unitigs.fa}
G21=${G21:-graph_21x}; U21=${U21:-reads21.unitigs.fa}
DEPTHS=${DEPTHS:-"42 21"}
export PYTHONPATH="$REPO/src/models:$REPO/src/eval:$REPO/src/assembly:${PYTHONPATH:-}"
mkdir -p "$OUT/logs"

GRAPHS_DONE=""
for d in $DEPTHS; do
  if [ "$d" = 42 ]; then G=$G42; U=$U42; else G=$G21; U=$U21; fi
  [ -d "$G" ] || { echo "missing graph folder $G (run from the folder that holds it)"; exit 1; }
  [ -s "$U" ] || { echo "missing unitig FASTA $U for $G (needed for the decision set D)"; exit 1; }
  GRAPHS_DONE="$GRAPHS_DONE $G:$U"
  for W in $WEIGHTS; do
    for M in $SELECTS; do
      echo "=== $G  sage  decision-weight $W  select $M  seeds $SEEDS  ($(date +%H:%M:%S))"
      python -u "$REPO/src/models/cv_fast.py" --graph-dir "$G" --model sage --features "$FEATURES" \
        --seeds "$SEEDS" --deterministic --resume --out-dir "$OUT" \
        --decision-weight "$W" --select-metric "$M" --unitigs "$U" \
        2>&1 | tee -a "$OUT/logs/cv_${G}_sage_${FEATURES}_dw${W}_${M}.log"
    done
  done
done

# --- node metrics over seeds (all labelled nodes), one row per setting ("graph" = graph + setting suffix)
python -u "$REPO/src/eval/aggregate_cv_seeds.py" --cv-dir "$OUT" --models sage --features "$FEATURES" \
  --out "$OUT/phase2_decision_A3"

# --- the same on the decision set D, per preds file, then mean +/- sd over seeds per setting
for gu in $GRAPHS_DONE; do
  G=${gu%%:*}; U=${gu#*:}
  files=$(ls "$OUT"/${G}_cv_${FEATURES}_seed*_preds.csv "$OUT"/${G}_dw*_cv_${FEATURES}_seed*_preds.csv \
             "$OUT"/${G}_seldauroc_cv_${FEATURES}_seed*_preds.csv 2>/dev/null || true)
  [ -n "$files" ] || { echo "no preds files for $G in $OUT"; continue; }
  # shellcheck disable=SC2086
  python -u "$REPO/src/eval/decision_metrics.py" --unitigs "$U" --preds $files --min-len 64 \
    --out "$OUT/decision_metrics_${G}.csv" | tee "$OUT/logs/decision_metrics_${G}.log"
done
python - "$OUT" <<'PY'
import glob, os, re, sys
import pandas as pd
out = sys.argv[1]
fs = sorted(glob.glob(os.path.join(out, "decision_metrics_*.csv")))
if not fs:
    sys.exit("no decision_metrics_*.csv")
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
m = d.name.str.extract(r"^(?P<setting>.+)_seed(?P<seed>\d+)$")
d = d.assign(setting=m.setting, seed=m.seed)
g = d.groupby(["setting", "subset"])
t = g[["AUROC", "AP", "MCC", "BalAcc"]].agg(["mean", "std"])
t.columns = [f"{a}_{b.replace('std', 'sd')}" for a, b in t.columns]
t.insert(0, "n_seeds", g.seed.nunique())
t.insert(1, "share_of_labelled", g.share_of_labelled.mean())
t = t.reset_index()
t.to_csv(os.path.join(out, "phase2_decision_D.csv"), index=False)
with open(os.path.join(out, "phase2_decision_D.md"), "w") as fh:
    fh.write("| setting | subset | seeds | share | AUROC | AP | MCC@0.5 |\n|---|---|---|---|---|---|---|\n")
    for _, r in t.iterrows():
        fh.write(f"| {r.setting} | {r.subset} | {r.n_seeds} | {r.share_of_labelled:.3f} | {r.AUROC_mean:.3f} +/- {r.AUROC_sd:.3f} "
                 f"| {r.AP_mean:.3f} +/- {r.AP_sd:.3f} | {r.MCC_mean:.3f} +/- {r.MCC_sd:.3f} |\n")
print(open(os.path.join(out, "phase2_decision_D.md")).read())
PY
echo "tables: $OUT/phase2_decision_A3.md (all labelled nodes), $OUT/phase2_decision_D.md (decision set D)"
echo "next: run the walker frontier (run_frontier.sh flags) on the best settings' preds and compare with frontier.py at matched N50"
