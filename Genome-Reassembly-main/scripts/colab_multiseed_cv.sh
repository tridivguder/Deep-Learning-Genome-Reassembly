#!/usr/bin/env bash
# colab_multiseed_cv.sh -- Phase 1 / E3 (A3): multi-seed genomic-block CV of {mlp, gcn, sage, gat} x seeds 0-4 x 5 folds
# at 21x and 42x on a Colab T4, then the A3 table (mean +/- sd over seeds).
#
# Recipe: cv_fast.py defaults --epochs 300 --patience 30 (the "300/30" recipe), hidden 64, dropout 0.3, lr 0.01,
# --features base, --block-size 5000000, 5 folds. --deterministic --resume are always on; with --resume a preempted
# Colab session just reruns this script and every finished (seed, fold) is skipped (checkpoints in $OUT/ckpt/).
#
# Colab (one cell each):
#   !pip -q install torch_geometric
#   from google.colab import drive; drive.mount('/content/drive')          # keep OUT on Drive so --resume survives
#   %cd /content/work                                                       # folder that holds graph_21x/ and graph_42x_cov70/
#   !OUT=/content/drive/MyDrive/cv_results_seeds bash /content/Genome-Reassembly-main/scripts/colab_multiseed_cv.sh
#
# Env overrides: REPO (repo root; default = this script's parent), OUT (default cv_results), SEEDS (default 0,1,2,3,4),
#   GRAPHS (default "graph_21x graph_42x_cov70"; graph_42x_cov70 is the corrected 42x graph used for all 42x CV results),
#   MODELS (default "mlp gcn sage gat"), FEATURES (default base),
#   GAT_HIDDEN / GAT_HEADS (default 64 / 4; use 32 / 2 if GAT runs out of GPU memory at 42x -- then say so in the table).
# Outputs: $OUT/<graph>_cv_[<model>_]<features>_seed<N>_preds.csv / _summary.json, logs in $OUT/logs/,
#   and $OUT/cv_seeds_A3.csv, $OUT/cv_seeds_A3_per_seed.csv, $OUT/cv_seeds_A3.md.
set -euo pipefail
REPO=${REPO:-"$(cd "$(dirname "$0")/.." && pwd)"}
OUT=${OUT:-cv_results}
SEEDS=${SEEDS:-0,1,2,3,4}
GRAPHS=${GRAPHS:-"graph_21x graph_42x_cov70"}
MODELS=${MODELS:-"mlp gcn sage gat"}
FEATURES=${FEATURES:-base}
GAT_HIDDEN=${GAT_HIDDEN:-64}
GAT_HEADS=${GAT_HEADS:-4}
export PYTHONPATH="$REPO/src/models:$REPO/src/eval:${PYTHONPATH:-}"
mkdir -p "$OUT/logs"

for G in $GRAPHS; do
  [ -d "$G" ] || { echo "missing graph folder $G (run from the folder that holds it)"; exit 1; }
  for M in $MODELS; do
    EXTRA=""
    [ "$M" = gat ] && EXTRA="--hidden $GAT_HIDDEN --heads $GAT_HEADS"
    echo "=== $G  $M  seeds $SEEDS  ($(date +%H:%M:%S))"
    # shellcheck disable=SC2086
    python -u "$REPO/src/models/cv_fast.py" --graph-dir "$G" --model "$M" --features "$FEATURES" \
      --seeds "$SEEDS" --deterministic --resume --out-dir "$OUT" $EXTRA 2>&1 | tee -a "$OUT/logs/cv_${G}_${M}_${FEATURES}.log"
  done
done

# shellcheck disable=SC2086
python -u "$REPO/src/eval/aggregate_cv_seeds.py" --cv-dir "$OUT" --graphs $GRAPHS --models $MODELS \
  --features "$FEATURES" --out "$OUT/cv_seeds_A3"
echo "A3 table: $OUT/cv_seeds_A3.md"
