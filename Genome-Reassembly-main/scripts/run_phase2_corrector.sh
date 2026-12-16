#!/bin/bash
# run_phase2_corrector.sh -- Phase 2 / M5, M6, M7: corrector feature + tuning, reference-free thresholds, length & label breakdowns.
# Run in WSL inside tmux:  bash scripts/run_phase2_corrector.sh [flank tune retrain threshold lengths labels]   (default: all, in order)
#   flank      M6a: flank_repeat_prob.py (60 bp flanks of candidates against BCALM unitigs + GraphSAGE CV preds), then cut_ml.py
#              --extra-feats --no-fasta to measure grouped-CV AP/AUROC gain over assembly_break_ml2.
#   tune       M6b: cut_tune.py nested grouped CV (AP objective; NEVER uses QUAST) on base and base+flank features.
#   retrain    M6a/b: 5-seed cut_ml.py with the tuned (--hgb-lr, --hgb-iter, --cw-cap) + flank features, QUAST, and V2 frontier.py vs mlcut.
#   threshold  M5: choose_threshold.py --mode corrector --model xfer_rel, calibrated and frozen on 21x, applied without reference to 42x
#              (and 7x if present), then cut at t*, QUAST, and evaluation-only comparison against the frontier.
#   lengths    M7 / B5: errors_by_length.py (<1 kb, 1-5 kb, >=5 kb) on the corrector (+ metaMIC) QUAST report.
#   labels     M7 / B6: label_sensitivity.py comparing RepeatMasker against any built alternative label dirs (endmult, linklabel).
# Env overrides: WORK (~/work), OUT (phase2_corrector), C42/W42/D42 (megahit_42x/final.contigs.fa, windows_mh_w64.csv, assembly_break_ml2),
#   U42/PS42/G42 (work42/reads42.unitigs.fa, cv_results_42x70/graph_42x_cvs_base_preds.csv, graph_42x_cov70),
#   D21/D7 (assembly_break_ml_21x, assembly_break_ml_7x), SEEDS ("0 1 2 3 4"), THRS ("0.3 0.5 0.7"), BOOT (1000).
# Existing outputs are skipped (delete them to redo). Nothing existing is overwritten.
set -e
REPO=${DL_REPO:-"$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"}
WORK=${WORK:-~/work}
OUT=${OUT:-phase2_corrector}
STEPS="${*:-flank tune retrain threshold lengths labels}"
C42=${C42:-megahit_42x/final.contigs.fa}; W42=${W42:-windows_mh_w64.csv}; D42=${D42:-assembly_break_ml2}
U42=${U42:-work42/reads42.unitigs.fa}; PS42=${PS42:-cv_results_42x70/graph_42x_cvs_base_preds.csv}; G42=${G42:-graph_42x_cov70}
D21=${D21:-assembly_break_ml_21x}; D7=${D7:-assembly_break_ml_7x}; G=${G:-genome.fasta}
# 7x contigs/windows (were never set, so the 7x M5 step always skipped). TODO(owner): confirm both names.
C7=${C7:-megahit_7x/final.contigs.fa}; W7=${W7:-windows_mh7_w64.csv}
SEEDS=${SEEDS:-"0 1 2 3 4"}; THRS=${THRS:-"0.3 0.5 0.7"}; BOOT=${BOOT:-1000}

CUT_ML=$REPO/src/assembly/cut_ml.py
FLANK=$REPO/src/assembly/flank_repeat_prob.py
TUNE=$REPO/src/assembly/cut_tune.py
CHOOSE=$REPO/src/eval/choose_threshold.py
FRONT=$REPO/src/eval/frontier.py
ELEN=$REPO/src/eval/errors_by_length.py
LSENS=$REPO/src/eval/label_sensitivity.py

cd "$WORK"
mkdir -p "$OUT"
if command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate gnn
fi
export PATH=$PATH:~/miniforge3/bin
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
copy_paf() {
  local src=$1 dst=$2
  mkdir -p "$dst"
  if [ -s "$src/contigs_vs_ref_quastlike.paf" ] && [ ! -s "$dst/contigs_vs_ref_quastlike.paf" ]; then
    cp "$src/contigs_vs_ref_quastlike.paf" "$dst/"
    [ -f "$src/contigs_vs_ref_quastlike.paf.meta" ] && cp "$src/contigs_vs_ref_quastlike.paf.meta" "$dst/"
  fi
}

# ---------------- M6a: flank repeat-probability feature ----------------
FL=$OUT/flank_nprob_42x.csv
if has flank; then
  for f in "$C42" "$D42/candidates_scored.csv" "$U42" "$PS42"; do
    [ -s "$f" ] || { echo "flank: missing $f, skipped"; FL=""; break; }
  done
  if [ -n "$FL" ]; then
    [ -s "$FL" ] || python "$FLANK" --contigs "$C42" --cand "$D42/candidates_scored.csv" \
      --unitigs "$U42" --preds "$PS42" --out "$FL" | tee "$OUT/flank_nprob_42x.log"
    FD=$OUT/flank_cv_42x
    copy_paf "$D42" "$FD"
    [ -s "$FD/candidates_scored.csv" ] || SEED=0 python "$CUT_ML" --contigs "$C42" --windows "$W42" --genome "$G" \
      --paf "$FD/contigs_vs_ref_quastlike.paf" --extra-feats "$FL" --no-fasta --out-dir "$FD" > "$FD/cut_ml.log" 2>&1
    echo "===== M6a grouped CV: base ($D42) vs +flank ($FD)"
    [ -s "$D42/cut_ml.log" ] && echo "  base : $(grep -m1 '^pooled' "$D42/cut_ml.log" || true)"
    echo "  flank: $(grep -m1 '^pooled' "$FD/cut_ml.log" || true)"
  fi
fi

# ---------------- M6b: nested grouped-CV tuning (no QUAST) ----------------
if has tune; then
  [ -s "$D42/candidates_scored.csv" ] || { echo "tune: missing $D42/candidates_scored.csv, skipped"; }
  if [ -s "$D42/candidates_scored.csv" ]; then
    [ -s "$OUT/tune_base_42x.csv" ] || python "$TUNE" --cand "$D42/candidates_scored.csv" \
      --out "$OUT/tune_base_42x.csv" | tee "$OUT/tune_base_42x.log"
    if [ -s "$OUT/flank_nprob_42x.csv" ]; then
      [ -s "$OUT/tune_flank_42x.csv" ] || python "$TUNE" --cand "$D42/candidates_scored.csv" \
        --extra-feats "$OUT/flank_nprob_42x.csv" --out "$OUT/tune_flank_42x.csv" | tee "$OUT/tune_flank_42x.log"
    fi
  fi
fi

# ---------------- M6a/b retrain (5 seeds) + QUAST + V2 frontier ----------------
if has retrain; then
  [ -s "$W42" ] && [ -s "$C42" ] || { echo "retrain: missing $C42 or $W42"; exit 1; }
  TJSON=""
  EXTRA=""
  if [ -s "$OUT/tune_flank_42x.json" ] && [ -s "$OUT/flank_nprob_42x.csv" ]; then
    TJSON="$OUT/tune_flank_42x.json"; EXTRA="--extra-feats $OUT/flank_nprob_42x.csv"
  elif [ -s "$OUT/tune_base_42x.json" ]; then
    TJSON="$OUT/tune_base_42x.json"
  elif [ -s "$OUT/flank_nprob_42x.csv" ]; then
    EXTRA="--extra-feats $OUT/flank_nprob_42x.csv"
  fi
  if [ -n "$TJSON" ]; then
    read -r LR IT CAP < <(python -c "import json; d=json.load(open('$TJSON'))['most_chosen']; print(d['lr'], d['max_iter'], d['cw_cap'])")
  else
    LR=0.08; IT=300; CAP=20
  fi
  echo "retrain M6: lr=$LR iter=$IT cw_cap=$CAP extra='$EXTRA'"
  THRS_CSV="$(echo $THRS | tr ' ' ',')"
  F="$OUT/fa"; mkdir -p "$F"
  ln -sfn "$PWD/$C42" "$F/mh_raw.fa"
  for f in "$D42"/mlcut_t*.fa; do [ -e "$f" ] && ln -sfn "$PWD/$f" "$F/$(basename "$f")"; done
  for S in $SEEDS; do
    SD="$OUT/m6_seed$S"
    copy_paf "$D42" "$SD"
    if [ ! -s "$SD/candidates_scored.csv" ]; then
      # shellcheck disable=SC2086
      SEED=$S python "$CUT_ML" --contigs "$C42" --windows "$W42" --genome "$G" --paf "$SD/contigs_vs_ref_quastlike.paf" \
        $EXTRA --hgb-lr "$LR" --hgb-iter "$IT" --cw-cap "$CAP" --thrs "$THRS_CSV" --out-dir "$SD" > "$SD/cut_ml.log" 2>&1
    fi
    echo "  seed $S: $(grep -m1 '^pooled' "$SD/cut_ml.log" || true)"
    for T in $THRS; do
      if [ "$S" = "0" ]; then ln -sfn "$PWD/$SD/mlcut_t$T.fa" "$F/m6_t$T.fa"
      else ln -sfn "$PWD/$SD/mlcut_t$T.fa" "$F/m6s${S}_t$T.fa"; fi
    done
  done
  if [ ! -s "$OUT/quast/report.tsv" ]; then
    conda activate quast
    quast.py "$F"/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o "$OUT/quast" > "$OUT/quast_stdout.txt" 2>&1
    conda activate gnn
  fi
  python "$FRONT" --report "$OUT/quast/report.tsv" --methods m6,mlcut,mh_raw --grid auto --fasta-dir "$F" \
    --parents "$C42" --boot "$BOOT" --compare m6,mlcut --out "$OUT/frontier_m6_vs_mlcut.csv" | tee "$OUT/frontier_m6_vs_mlcut.txt"
fi

# ---------------- M5: reference-free threshold (frozen on 21x -> 42x, 7x) ----------------
if has threshold; then
  if [ ! -s "$D21/candidates_scored.csv" ]; then
    echo "threshold: missing $D21/candidates_scored.csv (run run_cut_21x.sh first), skipped"
  else
    [ -s "$OUT/thr_corrector_21x.json" ] || python "$CHOOSE" --mode corrector --train-cand "$D21/candidates_scored.csv" \
      --model xfer_rel --save "$OUT/thr_corrector_21x.json" | tee "$OUT/thr_corrector_21x.log"
    for spec in "42x $D42 $C42 $W42" "7x $D7 $C7 $W7"; do
      set -- $spec; dep=$1; Dd=$2; Cd=$3; Wd=$4
      [ -s "$Dd/candidates_scored.csv" ] || { echo "threshold $dep: missing $Dd/candidates_scored.csv, skipped"; continue; }
      TD="$OUT/m5_$dep"; mkdir -p "$TD"
      python "$CHOOSE" --mode corrector --load "$OUT/thr_corrector_21x.json" \
        --target-cand "$Dd/candidates_scored.csv" | tee "$TD/choose.log"
      T_STAR=$(sed -n 's/.*t\* = \([^ ]*\) ->.*/\1/p' "$TD/choose.log" | tail -1)
      if [ -n "$T_STAR" ] && [ "$T_STAR" != "nan" ] && [ -s "$Cd" ] && [ -s "$Wd" ]; then
        copy_paf "$Dd" "$TD"
        [ -s "$TD/xfer_rel_t${T_STAR}.fa" ] || SEED=0 python "$CUT_ML" --contigs "$Cd" --windows "$Wd" --genome "$G" \
          --paf "$TD/contigs_vs_ref_quastlike.paf" --train-cand "$D21/candidates_scored.csv" \
          --xfer-thrs "$T_STAR" --save-xfer --out-dir "$TD" > "$TD/cut_ml.log" 2>&1
        if [ ! -s "$TD/quast/report.tsv" ]; then
          mkdir -p "$TD/fa"
          ln -sfn "$PWD/$TD/xfer_rel_t${T_STAR}.fa" "$TD/fa/xfer_rel_t${T_STAR}.fa"
          for f in "$Dd"/xfer_rel_t*.fa "$Dd"/mlcut_t*.fa; do [ -e "$f" ] && ln -sfn "$PWD/$f" "$TD/fa/$(basename "$f")"; done
          conda activate quast
          quast.py "$TD/fa"/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o "$TD/quast" > "$TD/quast_stdout.txt" 2>&1
          conda activate gnn
        fi
        python "$CHOOSE" --mode corrector --load "$OUT/thr_corrector_21x.json" --target-cand "$Dd/candidates_scored.csv" \
          --quast "$TD/quast/report.tsv" --quast-model xfer_rel | tee "$TD/quast_eval.log"
      fi
    done
  fi
fi

# ---------------- M7 / B5: misassemblies by contig length ----------------
if has lengths; then
  QR=""
  if [ -s phase1_corrector/quast/report.tsv ]; then
    QR="phase1_corrector/quast/report.tsv"; FD_LEN=phase1_corrector/fa
  elif [ -s "$D42/quast/report.tsv" ]; then
    QR="$D42/quast/report.tsv"; FD_LEN="$D42"
  fi
  if [ -n "$QR" ]; then
    python "$ELEN" --report "$QR" --fasta-dir "$FD_LEN" --out "$OUT/errors_by_length_42x.csv" | tee "$OUT/errors_by_length_42x.log"
  else
    echo "lengths: no corrector QUAST report.tsv found (phase1_corrector/quast or $D42/quast), skipped"
  fi
fi

# ---------------- M7 / B6: label sensitivity study ----------------
if has labels; then
  if [ ! -s "$PS42" ] || [ ! -d "$G42" ]; then
    echo "labels: missing $PS42 or $G42, skipped"
  else
    LABS="rmsk=$G42"
    [ -d graph_42x_endmult ] && LABS="$LABS endmult=graph_42x_endmult"
    [ -d graph_42x_linklabel ] && LABS="$LABS link=graph_42x_linklabel"
    if [ "$LABS" = "rmsk=$G42" ]; then
      echo "labels: note only rmsk=$G42 found (build graph_42x_endmult / graph_42x_linklabel for cross-label comparison)"
    fi
    # shellcheck disable=SC2086
    python "$LSENS" --preds "$PS42" --labels $LABS --out "$OUT/label_sensitivity_42x.csv" | tee "$OUT/label_sensitivity_42x.log"
  fi
fi
echo "PHASE2 CORRECTOR DONE (outputs in $WORK/$OUT)"
