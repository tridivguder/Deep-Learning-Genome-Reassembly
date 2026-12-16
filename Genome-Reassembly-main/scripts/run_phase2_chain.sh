#!/bin/bash
# run_phase2_chain.sh -- Phase 2, M4 (handoff B3): walker -> corrector chaining (see ../implementation_plan.md M4 (a), (b)).
# Run in WSL inside tmux:  bash scripts/run_phase2_chain.sh [walker windows cut xfer quast frontier]   (default: all, in order)
#   walker   the SAGE + rules + read-support walker contigs at $WT (default 0.7 0.9 0.97): run_frontier.sh's assembly_42x_frontier/
#            sage_t<thr>.fa if it exists, else made here into phase2_chain/walker/ with the SAME flags (--mode pred --min-len 64
#            --with-heuristic --cov-ratio 2 --support link_support_42x.csv --support-frac 0).
#   windows  contig_window_support.py (w 64, step 16, as run_break.sh) on each walker assembly (reads work42/frag_{1,2}.fastq).
#   cut      (a) cut_ml.py in-assembly block-CV, --drop-feats multi (walker contigs have no multi= tag), --thrs 0.3,0.5,0.7;
#            then prints, per walker threshold, the candidate count, positives and positive rate (the M4 risk check) BEFORE QUAST.
#   xfer     (b) cut_ml.py --train-cand assembly_break_ml2/candidates_scored.csv (trained on the MEGAHIT candidates; xfer_rel is the
#            normalised transfer). The cut_ml PAF of (a) is reused (same contigs, same .meta).
#   quast    one QUAST run (--min-contig 100 --fast) on: walker_t<w> (walker only), cvc<c>_t<w> (walker + in-assembly corrector at
#            corrector thr c), xfc<c>_t<w> (walker + transferred corrector, xfer_rel), for w in $WT, c in $CT (default 0.3 0.5 0.7).
#            Column names <method>_t<walker thr>, so each corrector threshold gives one curve over the walker thresholds.
#   frontier src/eval/frontier.py: every chain curve vs walker only (the full run_frontier.sh sage curve, its QUAST report reused)
#            and vs corrector only (MEGAHIT + learned cuts, assembly_break_ml2/quast: method mlcut), pairwise with --grid auto.
#            The corrector-only N50 range (~7-10 kb) is not expected to overlap the walker's (~1.5 kb); then the pair is reported as
#            "no common N50 range" and only the point table is printed.
# Needs cut_ml.py with --drop-feats (added separately; the script stops if it is missing). minimap2 from ~/miniforge3/bin.
# Env overrides: WORK (~/work), WT ("0.7 0.9 0.97"), CT ("0.3 0.5 0.7"), R1/R2 (work42/frag_1.fastq, frag_2.fastq), RS_BIN (read_support
#   binary, default $WORK/read_support), TRAIN_CAND (assembly_break_ml2/candidates_scored.csv), MIN_POS (30: warn below this many
#   positives), SEED (0), BOOT (1000). Existing outputs are skipped (delete them to redo). Nothing existing is overwritten.
set -e
REPO=${DL_REPO:-"$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"}
WORK=${WORK:-~/work}
STEPS="${*:-walker windows cut xfer quast frontier}"
WT=${WT:-"0.7 0.9 0.97"}; CT=${CT:-"0.3 0.5 0.7"}; MIN_POS=${MIN_POS:-30}; BOOT=${BOOT:-1000}; export SEED=${SEED:-0}
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; G=genome.fasta
PS=cv_results_42x70/graph_42x_cvs_base_preds.csv          # run_frontier.sh's [sage] predictions
R1=${R1:-work42/frag_1.fastq}; R2=${R2:-work42/frag_2.fastq}
TRAIN_CAND=${TRAIN_CAND:-assembly_break_ml2/candidates_scored.csv}
BASE=assembly_42x_frontier; CORR=assembly_break_ml2
OUT=phase2_chain; F=$OUT/fa
WALK=$REPO/src/assembly/repeat_aware_walker.py; WIN=$REPO/src/assembly/contig_window_support.py
CUT_ML=$REPO/src/assembly/cut_ml.py; FRONT=$REPO/src/eval/frontier.py
cd "$WORK"
RS_BIN=${RS_BIN:-$PWD/read_support}
mkdir -p $OUT/walker $F
if command -v conda >/dev/null 2>&1; then source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate gnn; fi
export PATH=$PATH:~/miniforge3/bin
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
tg() { echo $1 | tr -d .; }                                 # 0.3 -> 03
wfa() { if [ -s $BASE/sage_t$1.fa ]; then echo $BASE/sage_t$1.fa; else echo $OUT/walker/sage_t$1.fa; fi; }

# ---------------- walker contigs ----------------
if has walker; then
  for t in $WT; do
    if [ -s $BASE/sage_t$t.fa ]; then echo "walker t$t: using $BASE/sage_t$t.fa"; continue; fi
    f=$OUT/walker/sage_t$t.fa
    [ -s $f ] || python "$WALK" --unitigs $U --preds $PS --mode pred --thr $t --min-len 64 --with-heuristic --cov-ratio 2 \
        --support $S --support-frac 0 --out $f > $OUT/walker/sage_t$t.log
    echo "walker t$t: made $f: $(grep -E '^  contigs >= 100' $OUT/walker/sage_t$t.log)"
  done
fi

# ---------------- read-support windows ----------------
if has windows; then
  [ -x "$RS_BIN" ] || { echo "windows: read_support binary not found at $RS_BIN (set RS_BIN)"; exit 1; }
  for t in $WT; do
    d=$OUT/w$t; mkdir -p $d
    [ -s $d/windows_w64.csv ] && { echo "windows t$t exist"; continue; }
    cat $R1 $R2 | python "$WIN" --contigs $(wfa $t) --out $d/windows_w64.csv --w 64 --step 16 --binary "$RS_BIN" | tee $d/windows.log
  done
fi

# ---------------- (a) in-assembly corrector ----------------
if has cut; then
  python "$CUT_ML" --help | grep -q -- "--drop-feats" || { echo "cut: $CUT_ML has no --drop-feats flag yet; stop"; exit 1; }
  for t in $WT; do
    d=$OUT/w$t; mkdir -p $d/cv
    [ -s $d/windows_w64.csv ] || { echo "cut t$t: missing $d/windows_w64.csv (step windows)"; continue; }
    [ -s $d/cv/candidates_scored.csv ] || python "$CUT_ML" --contigs $(wfa $t) --windows $d/windows_w64.csv --genome $G --out-dir $d/cv \
        --thrs 0.3,0.5,0.7 --drop-feats multi > $d/cv/cut_ml.log 2>&1
  done
  echo "===== M4 risk check: candidates per walker assembly (in-assembly block-CV, --drop-feats multi)"
  printf "%-8s %10s %12s %10s %10s  %s\n" walker_t contigs candidates positives pos_rate pooled
  for t in $WT; do
    L=$OUT/w$t/cv/cut_ml.log; [ -s $L ] || { echo "$t: no log"; continue; }
    nc=$(grep -m1 -E "^[0-9,]+ contigs$" $L | cut -d' ' -f1)
    cl=$(grep -m1 -E "candidates \(count" $L || true)
    ncand=$(echo "$cl" | cut -d' ' -f1); npos=$(echo "$cl" | sed -E 's/.*positives ([0-9,]+).*/\1/')
    pr=$(grep -m1 "^pooled" $L | sed -E 's/.*positive rate ([0-9.]+%).*/\1/')
    printf "%-8s %10s %12s %10s %10s  %s\n" $t "$nc" "$ncand" "$npos" "$pr" "$(grep -m1 '^pooled' $L | cut -d'(' -f1)"
    [ "$(echo ${npos:-0} | tr -d ,)" -lt $MIN_POS ] 2>/dev/null && echo "  WARNING: only $npos positives at walker t$t: the block-CV corrector has little to learn from"
    grep -E "true breakpoints in" $L | sed 's/^/  /'
  done
fi

# ---------------- (b) transfer: trained on the MEGAHIT candidates ----------------
if has xfer; then
  [ -s $TRAIN_CAND ] || { echo "xfer: missing $TRAIN_CAND (run_cut_ml.sh)"; exit 1; }
  for t in $WT; do
    d=$OUT/w$t; mkdir -p $d/xfer
    [ -s $d/windows_w64.csv ] || { echo "xfer t$t: missing windows"; continue; }
    [ -s $d/xfer/xfer_rel_t0.7.fa ] && { echo "xfer t$t exists"; continue; }
    if [ -s $d/cv/contigs_vs_ref_quastlike.paf ] && [ ! -s $d/xfer/contigs_vs_ref_quastlike.paf ]; then
      cp $d/cv/contigs_vs_ref_quastlike.paf $d/xfer/; [ -f $d/cv/contigs_vs_ref_quastlike.paf.meta ] && cp $d/cv/contigs_vs_ref_quastlike.paf.meta $d/xfer/
    fi
    if ! python "$CUT_ML" --contigs $(wfa $t) --windows $d/windows_w64.csv --genome $G --out-dir $d/xfer --thrs 0.3,0.5,0.7 \
        --train-cand $TRAIN_CAND --drop-feats multi > $d/xfer/cut_ml.log 2>&1; then
      # xfer_rel drops multi itself, so the transfer does not need --drop-feats; retry without it if the combination fails
      echo "xfer t$t: run with --drop-feats multi failed (see $d/xfer/cut_ml_dropfeats.log); retrying without --drop-feats"
      mv $d/xfer/cut_ml.log $d/xfer/cut_ml_dropfeats.log
      python "$CUT_ML" --contigs $(wfa $t) --windows $d/windows_w64.csv --genome $G --out-dir $d/xfer --thrs 0.3,0.5,0.7 \
          --train-cand $TRAIN_CAND > $d/xfer/cut_ml.log 2>&1
    fi
    echo "xfer t$t:"; grep -E "^xfer_(raw|rel):" $d/xfer/cut_ml.log | sed 's/^/  /'
  done
fi

# ---------------- QUAST on walker-only and the chained assemblies ----------------
if has quast; then
  for t in $WT; do
    w=$(wfa $t); [ -s $w ] && ln -sfn $PWD/$w $F/walker_t$t.fa
    for c in $CT; do
      [ -s $OUT/w$t/cv/mlcut_t$c.fa ] && ln -sfn $PWD/$OUT/w$t/cv/mlcut_t$c.fa $F/cvc$(tg $c)_t$t.fa
      [ -s $OUT/w$t/xfer/xfer_rel_t$c.fa ] && ln -sfn $PWD/$OUT/w$t/xfer/xfer_rel_t$c.fa $F/xfc$(tg $c)_t$t.fa
    done
  done
  if [ ! -s $OUT/quast/report.tsv ]; then
    conda activate quast
    quast.py $F/*.fa -r $G --min-contig 100 --threads 4 --fast -o $OUT/quast > $OUT/quast_stdout.txt 2>&1
    conda activate gnn
  fi
  column -t -s$'\t' $OUT/quast/report.tsv | grep -E "^(Assembly|# misassemblies|N50|NGA50|Genome fraction)" || true
fi

# ---------------- frontier: chain vs walker only vs corrector only ----------------
if has frontier; then
  [ -s $OUT/quast/report.tsv ] || { echo "frontier: needs $OUT/quast/report.tsv (step quast)"; exit 1; }
  REP="--report $OUT/quast/report.tsv"; [ -s $BASE/quast/report.tsv ] && REP="$REP --report $BASE/quast/report.tsv"
  [ -s $CORR/quast/report.tsv ] && REP="$REP --report $CORR/quast/report.tsv"
  # point table: N50 and misassemblies of every relevant column
  python - $OUT/quast/report.tsv $BASE/quast/report.tsv $CORR/quast/report.tsv <<'P' | tee $OUT/points.txt
import csv, os, re, sys
for rp in sys.argv[1:]:
    if not os.path.exists(rp): print(f"(missing {rp})"); continue
    r = list(csv.reader(open(rp), delimiter="\t")); names = r[0][1:]; rows = {x[0]: dict(zip(names, x[1:])) for x in r[1:]}
    print(f"== {rp}")
    for n in names:
        if re.match(r"(walker|cvc\d+|xfc\d+|sage|mlcut)_t", n) or n == "mh_raw":
            print(f"  {n:<16} N50 {rows['N50'][n]:>7}  misassemblies {rows['# misassemblies'][n]:>6}  NGA50 {rows.get('NGA50', {}).get(n, '-'):>7}")
P
  CH=""; for c in $CT; do CH="$CH cvc$(tg $c) xfc$(tg $c)"; done
  for m in $CH; do
    for ref in sage walker mlcut; do
      o=$OUT/frontier_${m}_vs_$ref
      [ -s $o.csv ] && continue
      echo "===== frontier $m vs $ref"
      python "$FRONT" $REP --methods $m,$ref --grid auto --fasta-dir $F --boot $BOOT --compare $m,$ref --out $o.csv > $o.txt 2>&1 \
        && cat $o.txt || { echo "  no common N50 range (or missing columns) for $m vs $ref:"; tail -1 $o.txt; }
    done
  done
fi
echo "PHASE2 CHAIN DONE (outputs in $WORK/$OUT)"
