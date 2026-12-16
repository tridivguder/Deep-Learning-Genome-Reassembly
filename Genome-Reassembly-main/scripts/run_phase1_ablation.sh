#!/bin/bash
# run_phase1_ablation.sh -- Phase 1 / M6c (A4): feature-group ablation of the learned breakpoint classifier at 42x.
# Re-runs the grouped 5-fold CV of cut_ablation.py on candidates_scored.csv (written by cut_ml.py via run_cut_ml.sh into
# assembly_break_ml2/) for 7 feature sets x SEEDS seeds, and writes the A4 table (feature set, seed mean +/- sd of AP and
# AUROC) to results/assembly/cut_ablation_42x.csv in the repo. The full stdout goes to $D/cut_ablation.log.
# CPU only, a few minutes. Run in WSL (gnn env):  bash scripts/run_phase1_ablation.sh
# Env overrides: WORK (data folder, default ~/work), D (candidates folder, default assembly_break_ml2),
#   SEEDS (number of seeds 0..SEEDS-1, default 5), OUT_CSV (default <repo>/results/assembly/cut_ablation_42x.csv).
set -e
REPO=${DL_REPO:-"$(cd "$(dirname "$0")/.." && pwd)"}
WORK=${WORK:-~/work}
D=${D:-assembly_break_ml2}
SEEDS=${SEEDS:-5}
OUT_CSV=${OUT_CSV:-"$REPO/results/assembly/cut_ablation_42x.csv"}
cd "$WORK"
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate gnn
fi
[ -f "$D/candidates_scored.csv" ] || { echo "missing $WORK/$D/candidates_scored.csv (run scripts/run_cut_ml.sh first)"; exit 1; }
mkdir -p "$(dirname "$OUT_CSV")"
python "$REPO/src/assembly/cut_ablation.py" --cand "$D/candidates_scored.csv" --seeds "$SEEDS" --out "$OUT_CSV" 2>&1 | tee "$D/cut_ablation.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
echo "wrote $OUT_CSV (log: $WORK/$D/cut_ablation.log)"
