#!/bin/bash
# run_phase2_selection.sh -- Phase 2 / M1: are QUAST-free proxies good enough to select models? (../implementation_plan.md M1)
# For the 4 run_frontier.sh classifiers (sage, sagecnn, gbm, gbmh) x its 7 thresholds:
#   walk      rerun the walker with run_frontier.sh's exact flags (--mode pred --min-len 64 --with-heuristic --cov-ratio 2
#             --support link_support_42x.csv --support-frac 0) plus --paths. The FASTA is compared with the frontier one
#             (the walker is deterministic, so they must be identical; if so the copy is replaced by a symlink to save disk).
#   join      join_accuracy.py on all 28 .paths files with the unitig-vs-reference PAF (wrong joins; no QUAST)
#   decision  decision_metrics.py on the 4 CV preds files: AUROC / AP / MCC on all labelled nodes vs the decision set D
#   proxy     proxy_correlation.py: Spearman rho of each proxy vs the EXISTING frontier QUAST report
#             (assembly_42x_frontier/quast/report.tsv; QUAST is not rerun)
# Evaluation only: no label, split or existing output changes; everything goes to $WORK/$OUT. Skip-if-done per step.
# Run in WSL (gnn env), from anywhere:  bash scripts/run_phase2_selection.sh      (walker ~1 min per run, join a few min)
# Env overrides: WORK (default ~/work), OUT (default phase2_selection), STEPS (default "walk join decision proxy"),
#   GRID (matched-N50 grid for proxy_correlation, default its 1000..1500 42x walker grid; 'auto' allowed), FORCE=1 redo all.
set -e
REPO=${DL_REPO:-"$(cd "$(dirname "$0")/.." && pwd)"}
WORK=${WORK:-~/work}
OUT=${OUT:-phase2_selection}
STEPS=${STEPS:-"walk join decision proxy"}
GRID=${GRID:-}
FORCE=${FORCE:-0}
# --- exactly the inputs of run_frontier.sh ---
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; D=assembly_42x_frontier
declare -A PRED=( [sage]=cv_results_42x70/graph_42x_cvs_base_preds.csv [sagecnn]=cv_results_42x70/graph_42x_cvs_base_cnn_preds.csv
                  [gbm]=cv_gbm/gbm_nohomology_preds.csv [gbmh]=cv_gbm/gbm_homology_preds.csv )
MODELS="sage sagecnn gbm gbmh"
THRS="0.1 0.3 0.5 0.7 0.9 0.97 0.99"
PAF=work42/unitigs42_vs_ref.paf
cd "$WORK"
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate gnn
fi
PY="python"
A=$OUT/asm; mkdir -p "$A"
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
done_() { [ "$FORCE" != 1 ] && [ -s "$1" ]; }
[ -s "$U" ] || { echo "missing $U"; exit 1; }

# ---------------- walk: walker with --paths ----------------
if has walk; then
  for m in $MODELS; do
    P=${PRED[$m]}
    [ -s "$P" ] || { echo "walk $m: missing $P, skipped"; continue; }
    for t in $THRS; do
      f=$A/${m}_t$t.fa; pth=$A/${m}_t$t.paths
      if done_ "$pth"; then echo "walk $m t$t: done"; continue; fi
      rm -f "$f"
      $PY "$REPO/src/assembly/repeat_aware_walker.py" --unitigs $U --preds $P --mode pred --thr $t --min-len 64 --with-heuristic \
        --cov-ratio 2 --support $S --support-frac 0 --out "$f" --paths "$pth" > $A/${m}_t$t.log
      if [ -s "$D/${m}_t$t.fa" ]; then
        if cmp -s "$f" "$D/${m}_t$t.fa"; then
          rm -f "$f"; ln -s "$(cd "$D" && pwd)/${m}_t$t.fa" "$f"
          echo "walk $m t$t: identical to $D/${m}_t$t.fa (symlinked)"
        else
          echo "walk $m t$t: NOTE differs from $D/${m}_t$t.fa (preds or walker changed since the frontier run?); the proxy then refers to the new contigs"
        fi
      else
        echo "walk $m t$t: no frontier FASTA $D/${m}_t$t.fa to compare with"
      fi
    done
    echo "walk $m done"
  done
fi

# ---------------- join: join_accuracy.py ----------------
J=$OUT/join_accuracy.tsv
if has join; then
  if done_ "$J"; then echo "join: $J done"
  else
    [ -s "$PAF" ] || { echo "join: missing $PAF"; exit 1; }
    ls $A/*.paths >/dev/null 2>&1 || { echo "join: no .paths files in $A (run STEPS=walk first)"; exit 1; }
    $PY "$REPO/src/eval/join_accuracy.py" --paf $PAF --paths $A/*.paths --k 31 > "$J.tmp" && mv "$J.tmp" "$J"
    column -t -s $'\t' "$J" 2>/dev/null || cat "$J"
  fi
fi

# ---------------- decision: decision_metrics.py on the CV preds ----------------
DM=$OUT/decision_metrics_42x.csv
if has decision; then
  if done_ "$DM"; then echo "decision: $DM done"
  else
    items=""
    for m in $MODELS; do [ -s "${PRED[$m]}" ] && items="$items $m=${PRED[$m]}"; done
    [ -n "$items" ] || { echo "decision: no preds files found"; exit 1; }
    # shellcheck disable=SC2086
    $PY "$REPO/src/eval/decision_metrics.py" --unitigs $U --preds $items --min-len 64 \
      --thr "$(echo $THRS | tr ' ' ',')" --out "$DM" | tee $OUT/decision_metrics_42x.log
  fi
fi

# ---------------- proxy: proxy_correlation.py against the existing frontier QUAST report ----------------
if has proxy; then
  R=$D/quast/report.tsv
  [ -s "$R" ] || { echo "proxy: missing $R (run run_frontier.sh first)"; exit 1; }
  args=""
  [ -s "$J" ] && args="$args --join $J"
  [ -s "$DM" ] && args="$args --decision $DM"
  [ -n "$args" ] || { echo "proxy: neither $J nor $DM exists"; exit 1; }
  [ -n "$GRID" ] && args="$args --grid $GRID"
  # shellcheck disable=SC2086
  $PY "$REPO/src/eval/proxy_correlation.py" --report "$R" $args --asm-dir $A --models $MODELS --out $OUT/proxy_42x \
    | tee $OUT/proxy_42x.log
fi
echo "Phase 2 selection outputs in $WORK/$OUT"
