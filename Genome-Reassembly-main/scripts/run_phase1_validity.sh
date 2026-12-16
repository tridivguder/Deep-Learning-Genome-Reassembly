#!/bin/bash
# run_phase1_validity.sh -- Phase 1 validity checks V4, V5, V7 (see ../implementation_plan.md, ../optimization.md).
# Evaluation only: no label, split or default output changes. Existing result files are never overwritten (new dirs only).
#   V4  nested GBM node probabilities at 42x and 21x (gbm_cv_preds.py --nested-out), then the edge-model ablation
#       (edge_model.py) three ways, printed side by side:
#         base   = the old run (both directions, early stopping auto, single preds file)
#         dedup  = --dedup-metrics --no-es           (one direction per link, no early stopping)
#         nested = --dedup-metrics --no-es --nested-probs   (leak-free node probabilities as well)
#       Rule from the plan: rerun the predeh* walker rows only if AP(wrong) of a probability row moves by > 0.01.
#   V5  diagnose_misassemblies.py on the 42x best walker assemblies (model + rules + read support, assembly_42x_cov70/
#       predhs_t05, predhs_t09; sup0 for context) under --preset asm5 (old definition) and --preset quastlike.
#       Needs minimap2 (~/miniforge3/bin). The asm5 PAF already made by run_diagnose_42x.sh (diag_42x/) is reused.
#   V7  split_sensitivity.py on the 42x CV prediction files (the run_frontier.sh set) and the 21x GBM preds.
# Run in WSL inside tmux:  bash scripts/run_phase1_validity.sh      (CPU; GBM 5+10 fits per depth, minimap2 x 3)
# Env overrides: WORK (default ~/work), STEPS (default "v4 v5 v7"), MIN_COV_42 (graph_42x_cov70 build, default 0.7),
#   MIN_COV_21 (graph_21x build, default 0.9), G21 (default graph_21x), U21 (reads21.unitigs.fa), L21 (links_21x.csv).
set -e
REPO=${DL_REPO:-"$(cd "$(dirname "$0")/.." && pwd)"}
WORK=${WORK:-~/work}
STEPS=${STEPS:-"v4 v5 v7"}
MIN_COV_42=${MIN_COV_42:-0.7}; MIN_COV_21=${MIN_COV_21:-0.9}
G42=graph_42x_cov70; U42=work42/reads42.unitigs.fa; L42=links_42x.csv; PAF42=work42/unitigs42_vs_ref.paf
G21=${G21:-graph_21x}; U21=${U21:-reads21.unitigs.fa}; L21=${L21:-links_21x.csv}; PAF21=${PAF21:-unitigs21_vs_ref.paf}
G=genome.fasta
OUT=phase1_validity; mkdir -p "$WORK/$OUT"
cd "$WORK"
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate gnn
fi
export PATH=$PATH:~/miniforge3/bin
PY="python"
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }

# ---------------- V4: nested GBM probabilities + edge-model ablation ----------------
gbm_nested() {   # depth graph tag outdir
  local d=$1 g=$2 tag=$3 od=$4
  [ -d "$g" ] || { echo "V4 $d: missing $g, skipped"; return 0; }
  if [ -s "$od/nested/nested_f4.csv" ]; then echo "V4 $d: $od/nested done"; return 0; fi
  $PY "$REPO/src/models/gbm_cv_preds.py" --graph-dir "$g" --tag "$tag" --out-dir "$od" --nested-out "$od/nested" > "$od.log" 2>&1
  tail -3 "$od.log"
}
edge3() {   # depth unitigs links preds nested_dir
  local d=$1 u=$2 l=$3 p=$4 nd=$5 o=$OUT/edge_$1
  for f in "$u" "$l" "$p" "$nd/nested_f0.csv"; do [ -s "$f" ] || { echo "V4 $d edge: missing $f, skipped"; return 0; }; done
  mkdir -p "$o"
  [ -s "$o/base_metrics.csv" ] || $PY "$REPO/src/models/edge_model.py" --unitigs "$u" --links "$l" --preds "$p" \
      --out "$o/base_scores.csv" --metrics-out "$o/base_metrics.csv" > "$o/base.log" 2>&1
  [ -s "$o/dedup_metrics.csv" ] || $PY "$REPO/src/models/edge_model.py" --unitigs "$u" --links "$l" --preds "$p" \
      --dedup-metrics --no-es --out "$o/dedup_scores.csv" --metrics-out "$o/dedup_metrics.csv" > "$o/dedup.log" 2>&1
  [ -s "$o/nested_metrics.csv" ] || $PY "$REPO/src/models/edge_model.py" --unitigs "$u" --links "$l" --preds "$p" \
      --nested-probs "$nd" --dedup-metrics --no-es --out "$o/nested_scores.csv" --metrics-out "$o/nested_metrics.csv" > "$o/nested.log" 2>&1
  echo "===== V4 edge-model ablation, $d (GBM node probs; pooled held-out; per-fold in $o/*.log)"
  $PY - "$o" <<'P'
import sys, pandas as pd
o = sys.argv[1]; T = None
for k in ("base", "dedup", "nested"):
    m = pd.read_csv(f"{o}/{k}_metrics.csv"); m = m[m.fold == "pooled"].set_index("feature_set")[["AUROC", "AP_wrong"]]
    m.columns = [f"{c}_{k}" for c in m.columns]; T = m if T is None else T.join(m)
T["dAP_nested-dedup"] = T.AP_wrong_nested - T.AP_wrong_dedup
T["dAUROC_nested-dedup"] = T.AUROC_nested - T.AUROC_dedup
pd.set_option("display.width", 250); print(T.round(4).to_string()); T.to_csv(f"{o}/ablation_side_by_side.csv")
big = T[T["dAP_nested-dedup"].abs() > 0.01]
print("AP(wrong) moved by > 0.01 (rerun predeh* walker rows):", list(big.index) if len(big) else "none")
P
}
if has v4; then
  gbm_nested 42x $G42 gbm_nohomology $OUT/gbm42
  # the default preds from this rerun must equal cv_gbm/gbm_nohomology_preds.csv (same code path, same seed)
  [ -s cv_gbm/gbm_nohomology_preds.csv ] && { cmp -s cv_gbm/gbm_nohomology_preds.csv $OUT/gbm42/gbm_nohomology_preds.csv \
      && echo "V4 42x: rerun preds identical to cv_gbm/gbm_nohomology_preds.csv" \
      || echo "V4 42x: NOTE rerun preds differ from cv_gbm/gbm_nohomology_preds.csv (different graph or code version?)"; }
  gbm_nested 21x $G21 gbm21_nohomology $OUT/gbm21
  edge3 42x $U42 $L42 $OUT/gbm42/gbm_nohomology_preds.csv $OUT/gbm42/nested
  edge3 21x $U21 $L21 $OUT/gbm21/gbm21_nohomology_preds.csv $OUT/gbm21/nested
fi

# ---------------- V5: breakpoints under asm5 and quastlike ----------------
if has v5; then
  A=assembly_42x_cov70; P5=cv_results_42x70/graph_42x_cvs_base_preds.csv; D5=$OUT/diag_42x; mkdir -p $D5
  for spec in "predhs_t05 0.5" "predhs_t09 0.9" "sup0 0.5"; do
    set -- $spec; n=$1; thr=$2
    [ -s $A/$n.fa ] && [ -s $A/$n.paths ] || { echo "V5: missing $A/$n.fa/.paths, skipped"; continue; }
    for pr in asm5 quastlike; do
      o=$D5/${n}_$pr
      [ -s ${o}_summary.csv ] && { echo "V5 $n $pr done"; continue; }
      extra=""
      [ $pr = asm5 ] && [ -s diag_42x/${n}_contigs.paf ] && extra="--paf diag_42x/${n}_contigs.paf"
      echo "===== V5 $n preset $pr (annotation thr $thr)"
      $PY "$REPO/src/assembly/diagnose_misassemblies.py" --contigs $A/$n.fa --paths $A/$n.paths --unitigs $U42 --preds $P5 \
          --genome $G --thr $thr --threads 4 --preset $pr $extra --out $o > ${o}.log 2>&1
      grep -E "breakpoints|window|NO true repeat" ${o}.log || true
    done
  done
  $PY - $D5 <<'P'
import sys, glob, os, pandas as pd
rows = []
for f in sorted(glob.glob(f"{sys.argv[1]}/*_breakpoints.csv")):
    n = os.path.basename(f)[:-len("_breakpoints.csv")]; B = pd.read_csv(f) if os.path.getsize(f) > 1 else pd.DataFrame()
    rows.append({"run": n, "breakpoints": len(B), "near_repeat_%": round(100 * B.near_repeat.mean(), 1) if len(B) else None,
                 "near_repeat_missed": int(B.near_repeat_missed.sum()) if len(B) else 0,
                 "repeat_missed_%": round(100 * (B.cat == "repeat_missed").mean(), 1) if len(B) else None})
if rows:
    R = pd.DataFrame(rows); print("===== V5 summary (asm5 vs quastlike)"); print(R.to_string(index=False))
    R.to_csv(f"{sys.argv[1]}/v5_presets.csv", index=False)
P
  echo "V5: matching breakpoints to QUAST's misassembly list (+-200 bp) is a separate step (needs QUAST's contigs_reports)."
fi

# ---------------- V7: split sensitivity ----------------
if has v7; then
  if [ -s $PAF42 ] && [ -d $G42 ]; then
    F=""; N=""
    for spec in "sage cv_results_42x70/graph_42x_cvs_base_preds.csv" "sagecnn cv_results_42x70/graph_42x_cvs_base_cnn_preds.csv" \
                "gbm cv_gbm/gbm_nohomology_preds.csv" "gbmh cv_gbm/gbm_homology_preds.csv"; do
      set -- $spec; [ -s $2 ] && { F="$F $2"; N="$N $1"; }
    done
    [ -n "$F" ] && { [ -s $OUT/split_sens_42x.csv ] || $PY "$REPO/src/eval/split_sensitivity.py" --graph-dir $G42 --paf $PAF42 \
        --min-cov $MIN_COV_42 --preds $F --names $N --out $OUT/split_sens_42x.csv | tee $OUT/split_sens_42x.log; }
  else echo "V7 42x: missing $PAF42 or $G42, skipped"; fi
  if [ -s $PAF21 ] && [ -s $OUT/gbm21/gbm21_nohomology_preds.csv ]; then
    [ -s $OUT/split_sens_21x.csv ] || $PY "$REPO/src/eval/split_sensitivity.py" --graph-dir $G21 --paf $PAF21 \
        --min-cov $MIN_COV_21 --preds $OUT/gbm21/gbm21_nohomology_preds.csv --names gbm21 --out $OUT/split_sens_21x.csv \
        | tee $OUT/split_sens_21x.log
  fi
fi
echo "PHASE1 VALIDITY DONE (outputs in $WORK/$OUT)"
