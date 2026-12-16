#!/bin/bash
# build_graph_depth.sh DEPTH -- E7: build the BCALM2 k=31 unitig graph and its labels for the 21x or 7x subsample with the SAME steps
# as the 42x build (scripts/run_42x_bcalm.sh, then scripts/run_42x_labels.sh steps 2-5):
#   0  subsample the 42x library (work42/frag_{1,2}.fastq)                        [21x: "every 2nd pair", run_cut_21x.sh header]
#   1  bcalm -kmer-size 31 -abundance-min ABUN (7x -> 2, 21x -> 3: run_42x_bcalm.sh header)
#   2  minimap2 unitigs -> genome.fasta with the options in work42/preset.txt (the set run_42x_labels.sh found to reproduce the 21x PAF)
#   3  build_graph_and_labels.py (21x: default --min-cov 0.9 = graph_21x; 7x: --min-cov 0.7 = graph_7x_cov70)
#   4  label_links.py
#   5  read_support_features.py (both mates of the subsample)
# Usage (WSL, ~/work, gnn env, inside tmux; long job):  bash scripts/build_graph_depth.sh 21     or     bash scripts/build_graph_depth.sh 7
# Env overrides: WORK (~/work), ABUN, MEM (5000), CORES (nproc), THREADS (nproc), MIN_COV (21: 0.9, 7: 0.7), R1/R2 (subsampled reads),
#   SRC1/SRC2 (work42/frag_1.fastq, work42/frag_2.fastq), SUB_EVERY (keep every N-th pair; 21: 2, 7: must be set, see TODO),
#   U (unitig FASTA), PAF, GDIR (graph folder), LINKS, SUPPORT, PRESET (work42/preset.txt), G (genome.fasta), RMSK (rmsk_chr14.txt).
# Every step is skipped when its output exists (so an existing reads21.unitigs.fa / unitigs21_vs_ref.paf / graph_21x is reused, never
# overwritten). Missing inputs stop the script with a message. Labels, splits and thresholds are the scripts' own defaults.
set -euo pipefail
DEPTH=${1:-}
case "$DEPTH" in 21|21x) D=21;; 7|7x) D=7;; *) echo "usage: $0 21|7"; exit 1;; esac
REPO=${DL_REPO:-"$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"}
WORK=${WORK:-$HOME/work}
G=${G:-genome.fasta}; RMSK=${RMSK:-rmsk_chr14.txt}; PRESET=${PRESET:-work42/preset.txt}
MEM=${MEM:-5000}; CORES=${CORES:-$(nproc)}; THREADS=${THREADS:-$(nproc)}
SRC1=${SRC1:-work42/frag_1.fastq}; SRC2=${SRC2:-work42/frag_2.fastq}
if [ $D = 21 ]; then
  ABUN=${ABUN:-3}; MIN_COV=${MIN_COV:-0.9}; SUB_EVERY=${SUB_EVERY:-2}
  R1=${R1:-sub21_1.fastq}; R2=${R2:-sub21_2.fastq}                     # names used by run_cut_21x.sh
  U=${U:-reads21.unitigs.fa}; PAF=${PAF:-unitigs21_vs_ref.paf}          # names used by run_phase1_validity.sh / label_links.py usage
  GDIR=${GDIR:-graph_21x}; LINKS=${LINKS:-links_21x.csv}; SUPPORT=${SUPPORT:-link_support_21x.csv}
else
  ABUN=${ABUN:-2}; MIN_COV=${MIN_COV:-0.7}; SUB_EVERY=${SUB_EVERY:-}
  # TODO(owner): confirm the 7x file names. The drivers use reads.unitigs.fa (run_xfer_all.sh, resume_xfer.sh) and
  # transfer_predictions.py's usage says reads7.unitigs.fa; no script names the 7x reads, PAF, links or support files.
  R1=${R1:-sub7_1.fastq}; R2=${R2:-sub7_2.fastq}
  U=${U:-reads7.unitigs.fa}; PAF=${PAF:-unitigs7_vs_ref.paf}
  GDIR=${GDIR:-graph_7x_cov70}; LINKS=${LINKS:-links_7x.csv}; SUPPORT=${SUPPORT:-link_support_7x.csv}
fi
UBASE=${U%.unitigs.fa}

[ -d "$WORK" ] || { echo "build_graph_depth: WORK=$WORK does not exist"; exit 1; }
cd "$WORK"
export PATH=$PATH:$HOME/miniforge3/bin
# as env.sh: label_links.py imports repeat_aware_walker.py from src/assembly (in ~/work all scripts sit side by side as symlinks)
export PYTHONPATH="$REPO/src/graph:$REPO/src/models:$REPO/src/assembly:$REPO/src/eval:${PYTHONPATH:-}"
echo "build_graph_depth ${D}x: reads $R1 $R2, unitigs $U, PAF $PAF, graph $GDIR (min-cov $MIN_COV), links $LINKS, support $SUPPORT"

# ---- 0: subsample ----
if [ -s "$R1" ] && [ -s "$R2" ]; then
  echo "== 0/5 subsample: $R1 / $R2 exist"
else
  [ -s "$SRC1" ] && [ -s "$SRC2" ] || { echo "STOP: missing $SRC1 / $SRC2 (the 42x library) and $R1 / $R2"; exit 1; }
  # TODO(owner): confirm how the subsamples were made. Documented only: 21x = "every 2nd pair" (run_cut_21x.sh). Not documented: which
  # pair is kept (first or second of each N), and the rule for 7x (42x / 7x = 6 suggests every 6th pair, but that is a guess, so
  # SUB_EVERY must be set by hand for 7x). The record offset used here (keep pairs 0, N, 2N, ...) is also unconfirmed.
  [ -n "$SUB_EVERY" ] || { echo "STOP: set SUB_EVERY for ${D}x (keep every N-th pair; not documented, see the TODO in this script)"; exit 1; }
  echo "== 0/5 subsample: every ${SUB_EVERY}th pair of $SRC1 / $SRC2 -> $R1 / $R2 (UNCONFIRMED rule, see TODO)"
  for m in 1 2; do
    src=$SRC1; dst=$R1; [ $m = 2 ] && { src=$SRC2; dst=$R2; }
    awk -v n="$SUB_EVERY" 'int((NR - 1) / 4) % n == 0' "$src" > "$dst.tmp" && mv "$dst.tmp" "$dst"
  done
  echo "   reads per file: $(( $(wc -l < "$R1") / 4 ))"
fi

# ---- 1: BCALM2 (run_42x_bcalm.sh settings) ----
if [ -s "$U" ]; then
  echo "== 1/5 BCALM2: $U exists"
else
  command -v bcalm >/dev/null 2>&1 || { echo "STOP: bcalm not on PATH"; exit 1; }
  # TODO(owner): confirm that the original 21x / 7x builds used the same -max-memory / -nb-cores (only k and abundance are documented).
  printf "%s\n%s\n" "$R1" "$R2" > "files${D}.txt"
  date; echo "== 1/5 BCALM2 k=31 abundance-min=$ABUN max-memory=${MEM}MB cores=$CORES"
  bcalm -in "files${D}.txt" -kmer-size 31 -abundance-min "$ABUN" -nb-cores "$CORES" -max-memory "$MEM" -out "$UBASE" 2>&1 | tail -25
  date; ls -lh "$U"
  echo "   unitigs: $(grep -c '^>' "$U")"
fi

# ---- 2: minimap2 (options from the 42x preset search) ----
if [ -s "$PAF" ]; then
  echo "== 2/5 minimap2: $PAF exists"
else
  [ -s "$PRESET" ] || { echo "STOP: missing $PRESET (written by run_42x_labels.sh step 1)"; exit 1; }
  [ -s "$G" ] || { echo "STOP: missing $G"; exit 1; }
  # TODO(owner): confirm. preset.txt is the option set that reproduced >= 98% of the ORIGINAL 21x PAF lines (run_42x_labels.sh),
  # so it is the best available record of the 21x options; that the 7x PAF used the same options is not documented.
  OPTS=$(cat "$PRESET")
  echo "== 2/5 minimap2 $OPTS"
  minimap2 $OPTS -t "$THREADS" "$G" "$U" > "$PAF" 2> "${PAF%.paf}_minimap2.log"
  ls -lh "$PAF"
fi

# ---- 3: graph + labels ----
if [ -s "$GDIR/nodes_labels.csv" ]; then
  echo "== 3/5 graph + labels: $GDIR exists"
else
  [ -s "$RMSK" ] || { echo "STOP: missing $RMSK"; exit 1; }
  echo "== 3/5 graph + labels (--min-cov $MIN_COV)"
  python "$REPO/src/graph/build_graph_and_labels.py" --unitigs "$U" --paf "$PAF" --rmsk "$RMSK" --min-cov "$MIN_COV" --out-dir "$GDIR"
fi

# ---- 4: link labels ----
if [ -s "$LINKS" ]; then
  echo "== 4/5 link labels: $LINKS exists"
else
  echo "== 4/5 link labels"
  # as run_42x_labels.sh / run_mega_graph.sh: label_links.py defaults (its own --min-cov 0.9), even for the cov70 graphs.
  # TODO(owner): confirm that links_7x (if it was ever built) also used the default --min-cov 0.9.
  python "$REPO/src/graph/label_links.py" --unitigs "$U" --paf "$PAF" --out "$LINKS"
fi

# ---- 5: read support (both mates) ----
if [ -s "$SUPPORT" ]; then
  echo "== 5/5 read support: $SUPPORT exists"
else
  # the binary is built in WORK, as in run_42x_labels.sh (there the script ran from its ~/work symlink, so its default --binary was ~/work)
  [ -x read_support ] || gcc -O3 -march=native -o read_support "$REPO/src/graph/read_support.c"
  echo "== 5/5 read support"
  cat "$R1" "$R2" | python "$REPO/src/graph/read_support_features.py" --unitigs "$U" --reads - --links "$LINKS" --out "$SUPPORT" \n      --binary "$PWD/read_support"
fi
echo "GRAPH ${D}x DONE"
