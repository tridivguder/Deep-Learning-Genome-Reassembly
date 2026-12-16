#!/bin/bash
# run_transfer_assembly.sh -- assemble one target depth with (a) its own in-depth CV predictions,
# (b) predictions transferred from another depth (raw coverage), (c) transferred + depth-shift removed.
# Each runs your unchanged run_tradeoff.sh (same thresholds, same matched cov/random controls, same QUAST).
#
# Usage:  ./run_transfer_assembly.sh graph_42x reads42.unitigs.fa chr14.fasta [graph_21x] [all]
#         TARGET   UNITIGS_FASTA            GENOME         TRAIN     FEATURES
# Needs: cv_results/<TARGET>_xfer_<TRAIN>_{raw,norm}_<FEATURES>_preds.csv from transfer_predictions.py
#        cv_results/<TARGET>_cv_<FEATURES>_preds.csv (your existing in-depth predictions)
# Output folders: tradeoff_<TARGET>_indepth, tradeoff_<TARGET>_xfer_raw, tradeoff_<TARGET>_xfer_norm
# then:  python summarize_tradeoff.py --dir <folder>      for each one
# An existing finished folder (quast/report.tsv present) is skipped, so re-running is safe.
set -e
T=$1; U=$2; G=$3; TR=${4:-graph_21x}; F=${5:-all}
[ -n "$T" ] && [ -f "$U" ] && [ -f "$G" ] || { echo "usage: $0 TARGET unitigs.fa genome.fasta [TRAIN] [FEATURES]"; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
run() {   # name, preds
  local out=$1 p=$2
  [ -f "$p" ] || { echo "missing $p"; exit 1; }
  if [ -f "$out/quast/report.tsv" ]; then echo "$out already done, skipping"; return; fi
  echo "=== $out  (preds: $p) ==="
  OUT=$out "$HERE/run_tradeoff.sh" "$U" "$p" "$G"
}
run tradeoff_${T}_indepth  cv_results/${T}_cv_${F}_preds.csv
run tradeoff_${T}_xfer_raw  cv_results/${T}_xfer_${TR}_raw_${F}_preds.csv
run tradeoff_${T}_xfer_norm cv_results/${T}_xfer_${TR}_norm_${F}_preds.csv
echo "done. Compare the three folders at matched N50 (misassemblies, NGA50) with summarize_tradeoff.py."
