#!/bin/bash
# run_xfer_cut.sh -- E7: the caller of src/assembly/xfer_cut.py (corrector depth transfer WITHOUT recomputing features).
# xfer_cut.py trains the breakpoint classifier on one assembly's candidates_scored.csv (--train-cand, written by cut_ml.py) and cuts
# ANOTHER assembly with it (--contigs + its own --cand), in two variants:
#   xfer_raw  raw read-count features
#   xfer_rel  depth-normalised: cmin, cmean, lmed, rmed, flank_min divided by (contig median count + 1); cmed_contig and multi dropped
# It writes <out-dir>/xfer_{raw,rel}_t<thr>.fa and prints AUROC / AP and the cut count per threshold. SEED = HGB random_state (default 0).
#
# Default run here: the 21x-trained model scored at 42x and at 7x, seeds 0-4, thresholds 0.3,0.5,0.7, then QUAST per target depth.
# Depth shift: the +0.658 (42x) / -0.840 (7x) values in CLAUDE.md are the median cov_log shifts that transfer_fast.py /
# transfer_predictions.py compute THEMSELVES for the node classifier (variant "norm"). xfer_cut.py has no shift argument; its depth
# handling is xfer_rel above. So nothing is passed here; the values are printed for reference only.
# The only call documented before this driver is scripts/finish_21x.sh (42x-trained -> 21x, seed 0); the same run with this driver:
#   TRAIN=assembly_break_ml2 TARGETS=21x SEEDS=0 bash scripts/run_xfer_cut.sh
#
# Run in WSL (gnn env; QUAST in the quast env):  bash scripts/run_xfer_cut.sh
# Env overrides (paths are relative to WORK):
#   WORK (~/work), OUT (xfer_cut), TRAIN (assembly_break_ml_21x: folder with the training candidates_scored.csv), TRAIN_TAG (21x),
#   TARGETS ("42x 7x"), SEEDS ("0 1 2 3 4"), THRS (0.3,0.5,0.7 = the xfer_cut.py default), G (genome.fasta), QUAST (1; 0 = skip QUAST),
#   QUAST_THREADS (4), D42/C42 (assembly_break_ml2, megahit_42x/final.contigs.fa), D21/C21 (assembly_break_ml_21x,
#   megahit_21x/final.contigs.fa), D7/C7 (assembly_break_ml_7x, megahit_7x/final.contigs.fa).
#   D<x> = folder holding that depth's candidates_scored.csv (cut_ml.py output), C<x> = the contigs those candidates were made from.
# Output: $OUT/<TRAIN_TAG>_to_<target>/seed<S>/xfer_{raw,rel}_t<thr>.fa + xfer_cut.log; $OUT/<TRAIN_TAG>_to_<target>/fa/ (links
#   s<S>_xfer_{raw,rel}_t<thr>.fa and mh_raw.fa) and .../quast/report.tsv. Existing outputs are skipped (delete them to redo).
# A target whose inputs are missing is skipped with a message. Nothing existing is overwritten.
set -euo pipefail
REPO=${DL_REPO:-"$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"}
WORK=${WORK:-$HOME/work}
OUT=${OUT:-xfer_cut}
TRAIN=${TRAIN:-assembly_break_ml_21x}; TRAIN_TAG=${TRAIN_TAG:-21x}
TARGETS=${TARGETS:-"42x 7x"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
THRS=${THRS:-0.3,0.5,0.7}
G=${G:-genome.fasta}
QUAST=${QUAST:-1}; QUAST_THREADS=${QUAST_THREADS:-4}
D42=${D42:-assembly_break_ml2};    C42=${C42:-megahit_42x/final.contigs.fa}
D21=${D21:-assembly_break_ml_21x}; C21=${C21:-megahit_21x/final.contigs.fa}
D7=${D7:-assembly_break_ml_7x};    C7=${C7:-megahit_7x/final.contigs.fa}   # TODO(owner): confirm the 7x MEGAHIT contig and corrector folder names (no driver in scripts/ builds them)
XFER=$REPO/src/assembly/xfer_cut.py

[ -d "$WORK" ] || { echo "run_xfer_cut: WORK=$WORK does not exist, nothing to do"; exit 0; }
cd "$WORK"
[ -s "$TRAIN/candidates_scored.csv" ] || { echo "run_xfer_cut: missing $WORK/$TRAIN/candidates_scored.csv (run cut_ml.py for that depth, e.g. run_cut_21x.sh), skipped"; exit 0; }
if command -v conda >/dev/null 2>&1; then
  set +u; source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate gnn; set -u
fi
export PATH=$PATH:$HOME/miniforge3/bin
echo "run_xfer_cut: train $TRAIN ($TRAIN_TAG) -> targets [$TARGETS], seeds [$SEEDS], thresholds $THRS"
echo "  (reference only: node-classifier depth shifts reported in CLAUDE.md, 21x -> 42x +0.658, 21x -> 7x -0.840; not used by xfer_cut.py)"

for dep in $TARGETS; do
  case $dep in
    42x) Dd=$D42; Cd=$C42;;
    21x) Dd=$D21; Cd=$C21;;
    7x)  Dd=$D7;  Cd=$C7;;
    *)   echo "target $dep: unknown depth (use 42x, 21x or 7x), skipped"; continue;;
  esac
  if [ ! -s "$Dd/candidates_scored.csv" ] || [ ! -s "$Cd" ]; then
    echo "target $dep: missing $Dd/candidates_scored.csv or $Cd, skipped"; continue
  fi
  TD=$OUT/${TRAIN_TAG}_to_$dep; mkdir -p "$TD/fa"
  last_thr=${THRS##*,}
  for S in $SEEDS; do
    SD=$TD/seed$S; mkdir -p "$SD"
    if [ -s "$SD/xfer_rel_t$last_thr.fa" ]; then
      echo "target $dep seed $S: exists"
    else
      SEED=$S python "$XFER" --contigs "$Cd" --cand "$Dd/candidates_scored.csv" --train-cand "$TRAIN/candidates_scored.csv" \
        --out-dir "$SD" --thrs "$THRS" > "$SD/xfer_cut.log" 2>&1 || { echo "target $dep seed $S: xfer_cut.py failed (see $SD/xfer_cut.log)"; continue; }
    fi
    echo "target $dep seed $S: $(grep -E '^xfer_(raw|rel):' "$SD/xfer_cut.log" | tr '\n' ' ')"
    for f in "$SD"/xfer_raw_t*.fa "$SD"/xfer_rel_t*.fa; do
      if [ -e "$f" ]; then ln -sfn "$PWD/$f" "$TD/fa/s${S}_$(basename "$f")"; fi
    done
  done
  ln -sfn "$PWD/$Cd" "$TD/fa/mh_raw.fa"
  if [ "$QUAST" = "1" ]; then
    if [ -s "$TD/quast/report.tsv" ]; then echo "target $dep: QUAST exists ($TD/quast/report.tsv)"; continue; fi
    [ -s "$G" ] || { echo "target $dep: missing $G, QUAST skipped"; continue; }
    if command -v conda >/dev/null 2>&1; then set +u; conda activate quast; set -u; fi
    if command -v quast.py >/dev/null 2>&1; then
      # same QUAST settings as every corrector run (finish_21x.sh, run_cut_21x.sh, run_cut_seeds.sh)
      quast.py "$TD/fa"/*.fa -r "$G" --min-contig 100 --threads "$QUAST_THREADS" --fast -o "$TD/quast" > "$TD/quast_stdout.txt" 2>&1 \
        && column -t -s$'\t' "$TD/quast/report.tsv" | grep -E "^(Assembly|# contigs  |N50|NGA50|# misassemblies|Genome fraction)" \
        || echo "target $dep: QUAST failed (see $TD/quast_stdout.txt)"
    else
      echo "target $dep: quast.py not found, QUAST skipped"
    fi
    if command -v conda >/dev/null 2>&1; then set +u; conda activate gnn; set -u; fi
  fi
done
echo "run_xfer_cut: done. Compare at matched N50 (e.g. src/eval/frontier.py --report <dir>/quast/report.tsv) against the in-depth mlcut runs."
