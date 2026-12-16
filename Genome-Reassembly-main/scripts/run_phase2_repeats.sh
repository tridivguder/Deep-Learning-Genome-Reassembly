#!/bin/bash
# run_phase2_repeats.sh -- Phase 2, M3: missed-repeat diagnostic, then the --short-rule walker fix (see ../implementation_plan.md M3).
# Run in WSL inside tmux:  bash scripts/run_phase2_repeats.sh [diag breakdown sweep quast frontier rediag]   (default: all, in order)
#   diag      diagnose_misassemblies.py --preset quastlike on the 42x SAGE + rules + support walker runs (assembly_42x_cov70/predhs_t05,
#             predhs_t09). Reuses run_phase1_validity.sh's phase1_validity/diag_42x/<run>_quastlike_* if present, else writes to
#             phase2_repeats/diag/. Needs minimap2 (~/miniforge3/bin).
#   breakdown missed_repeat_breakdown.py on each: tables (length class, prob band, RepeatMasker family, fork degree) + the M3 verdict.
#   sweep     repeat_aware_walker.py with run_frontier.sh's SAGE flags (--mode pred --min-len 64 --with-heuristic --cov-ratio 2
#             --support link_support_42x.csv --support-frac 0) at run_frontier.sh's thresholds, plus --short-rule R, R in $R_LIST.
#             Outputs phase2_repeats/fa/sr<R>_t<thr>.fa (+ .paths, .log). The baseline is run_frontier.sh's assembly_42x_frontier/sage_t*.fa
#             (same flags without --short-rule); its QUAST report is reused, not rerun.
#   quast     one QUAST run (--min-contig 100 --fast) on the new sr*.fa only.
#   frontier  src/eval/frontier.py (V2 metric, 1000 bootstrap replicates): sr<R> vs sage at matched N50, --grid auto.
#   rediag    diagnose (quastlike) + breakdown again on the short-rule runs at $DIAG_T, to see how the breakdown moved.
# Note: under --with-heuristic --cov-ratio 2 the coverage branch of --short-rule with R >= 2 is redundant (those joins are refused by
# the coverage-ratio rule already), so R = 2, 3, 5 differ only through the degree branch (--short-deg). The sweep prints whether the
# R values gave identical assemblies; try e.g. R_LIST="1.5 2" to make the coverage branch bite.
# Env overrides: WORK (~/work), R_LIST ("2 3 5"), THRS (run_frontier.sh's "0.1 0.3 0.5 0.7 0.9 0.97 0.99"), SHORT_DEG (2),
#   DIAG_T ("0.5 0.9"), BOOT (1000).  Existing outputs are skipped (delete them to redo). Nothing existing is overwritten.
set -e
REPO=${DL_REPO:-"$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"}   # works through the ~/work symlink too
WORK=${WORK:-~/work}
STEPS="${*:-diag breakdown sweep quast frontier rediag}"
R_LIST=${R_LIST:-"2 3 5"}; THRS=${THRS:-"0.1 0.3 0.5 0.7 0.9 0.97 0.99"}; SHORT_DEG=${SHORT_DEG:-2}; DIAG_T=${DIAG_T:-"0.5 0.9"}
BOOT=${BOOT:-1000}
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; G=genome.fasta
PS=cv_results_42x70/graph_42x_cvs_base_preds.csv          # run_frontier.sh's [sage] predictions
LAB=graph_42x_cov70/nodes_labels.csv                       # RepeatMasker family (evaluation only)
A=assembly_42x_cov70; P1=phase1_validity/diag_42x; BASE=assembly_42x_frontier
OUT=phase2_repeats; F=$OUT/fa
WALK=$REPO/src/assembly/repeat_aware_walker.py; DIAG=$REPO/src/assembly/diagnose_misassemblies.py
BRK=$REPO/src/assembly/missed_repeat_breakdown.py; FRONT=$REPO/src/eval/frontier.py
cd "$WORK"
mkdir -p $OUT/diag $OUT/m3 $F
if command -v conda >/dev/null 2>&1; then source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate gnn; fi
export PATH=$PATH:~/miniforge3/bin
has() { case " $STEPS " in *" $1 "*) return 0;; esac; return 1; }
tg() { echo $1 | tr -d .; }                                 # 0.5 -> 05 (run_42x_assembly.sh's tag)

diag_one() {   # contigs paths thr outprefix
  [ -s ${4}_breakpoints.csv ] && { echo "diag $4 exists"; return 0; }
  python "$DIAG" --contigs $1 --paths $2 --unitigs $U --preds $PS --genome $G --thr $3 --threads 4 --preset quastlike --out $4 > ${4}.log 2>&1
  grep -E "breakpoints|window|NO true repeat" ${4}.log || true
}
brk_one() {    # breakpoints paths thr outprefix
  [ -s $1 ] || { echo "breakdown: missing $1, skipped"; return 0; }
  python "$BRK" --breakpoints $1 --paths $2 --unitigs $U --preds $PS --labels $LAB --thr $3 --min-len 64 --out $4 > ${4}.log 2>&1
  echo "===== M3 breakdown $(basename $4)"; sed -n '/===== M3 verdict/,$p' ${4}.log
}
base_bp() {    # where the baseline quastlike breakpoints of run $1 live (Phase 1 output preferred)
  if [ -s $P1/${1}_quastlike_breakpoints.csv ]; then echo $P1/${1}_quastlike; else echo $OUT/diag/${1}_quastlike; fi
}

# ---------------- diag + breakdown on the baseline walker runs ----------------
for t in $DIAG_T; do
  n=predhs_t$(tg $t)
  if has diag; then
    if [ -s $P1/${n}_quastlike_breakpoints.csv ]; then echo "diag $n: reusing $P1/${n}_quastlike_*"
    elif [ -s $A/$n.fa ] && [ -s $A/$n.paths ]; then echo "===== diag $n (quastlike, thr $t)"; diag_one $A/$n.fa $A/$n.paths $t $OUT/diag/${n}_quastlike
    else echo "diag: missing $A/$n.fa/.paths (run run_42x_assembly.sh with OUT=$A), skipped"; fi
  fi
  has breakdown && brk_one $(base_bp $n)_breakpoints.csv $A/$n.paths $t $OUT/m3/${n}
done

# ---------------- short-rule walker sweep ----------------
if has sweep; then
  for R in $R_LIST; do
    for t in $THRS; do
      f=$F/sr${R}_t$t.fa
      [ -s $f ] || python "$WALK" --unitigs $U --preds $PS --mode pred --thr $t --min-len 64 --with-heuristic --cov-ratio 2 \
          --support $S --support-frac 0 --short-rule $R --short-deg $SHORT_DEG --out $f --paths $F/sr${R}_t$t.paths > $F/sr${R}_t$t.log
      grep -E "^short-rule|^  contigs >= 100" $F/sr${R}_t$t.log | tr '\n' ' '; echo "[R $R thr $t]"
    done
  done
  set -- $R_LIST
  for R in "$@"; do [ $R = $1 ] && continue
    same=1; for t in $THRS; do cmp -s $F/sr${1}_t$t.fa $F/sr${R}_t$t.fa || same=0; done
    [ $same = 1 ] && echo "note: --short-rule $R gave the SAME assemblies as $1 at every threshold (coverage branch redundant under --cov-ratio 2)"
  done
  for t in $THRS; do [ -e $F/sage_t$t.fa ] || { [ -s $BASE/sage_t$t.fa ] && ln -sfn $PWD/$BASE/sage_t$t.fa $F/sage_t$t.fa; }; done   # lengths for frontier.py
fi

# ---------------- QUAST on the new assemblies ----------------
if has quast; then
  if [ ! -s $OUT/quast/report.tsv ]; then
    conda activate quast
    quast.py $(ls $F/sr*_t*.fa) -r $G --min-contig 100 --threads 4 --fast -o $OUT/quast > $OUT/quast_stdout.txt 2>&1
    conda activate gnn
  fi
  column -t -s$'\t' $OUT/quast/report.tsv | grep -E "^(Assembly|# misassemblies|N50|NGA50|Genome fraction)" || true
fi

# ---------------- frontier metric vs the baseline ----------------
if has frontier; then
  [ -s $OUT/quast/report.tsv ] || { echo "frontier: needs $OUT/quast/report.tsv (step quast)"; exit 1; }
  [ -s $BASE/quast/report.tsv ] || { echo "frontier: needs the baseline $BASE/quast/report.tsv (run_frontier.sh)"; exit 1; }
  M=sage; CMP=""; for R in $R_LIST; do M=$M,sr$R; CMP="$CMP --compare sr$R,sage"; done
  python "$FRONT" --report $BASE/quast/report.tsv --report $OUT/quast/report.tsv --methods $M --grid auto --fasta-dir $F --boot $BOOT \
      $CMP --out $OUT/frontier_shortrule.csv | tee $OUT/frontier_shortrule.txt \
    || echo "frontier: --grid auto failed (no common N50 range?); see $OUT/quast/report.tsv"
  # the headline anchors of the walker frontier (CLAUDE.md: 94 at N50 1,363 and 484 at 1,513), if both curves reach them
  python "$FRONT" --report $BASE/quast/report.tsv --report $OUT/quast/report.tsv --methods $M --grid 1363,1513 --fasta-dir $F --boot $BOOT \
      $CMP --out $OUT/frontier_shortrule_anchors.csv | tee $OUT/frontier_shortrule_anchors.txt || true
fi

# ---------------- diagnostic again after the fix ----------------
if has rediag; then
  for R in $R_LIST; do
    for t in $DIAG_T; do
      n=sr${R}_t$t
      [ -s $F/$n.fa ] && [ -s $F/$n.paths ] || { echo "rediag: missing $F/$n.fa (step sweep), skipped"; continue; }
      echo "===== rediag $n"; diag_one $F/$n.fa $F/$n.paths $t $OUT/diag/${n}_quastlike
      brk_one $OUT/diag/${n}_quastlike_breakpoints.csv $F/$n.paths $t $OUT/m3/$n
    done
  done
  python - $OUT/m3 <<'P'
import glob, os, sys, pandas as pd
rows = []
for f in sorted(glob.glob(f"{sys.argv[1]}/*_rows.csv")):
    D = pd.read_csv(f); n = os.path.basename(f)[:-len("_rows.csv")]
    rows.append({"run": n, "near_repeat_bps": len(D), "short_join_%": round(100 * D.join_len_class.str.startswith("<").mean(), 1),
                 "missed_%": round(100 * (D.status == "missed").mean(), 1),
                 "missed_mid_0.3-0.9_%": round(100 * ((D.status == "missed") & D.culprit_prob.between(0.3, 0.9, inclusive="left")).mean(), 1),
                 "fork3+_%": round(100 * (D.fork_class == "3+").mean(), 1)})
if rows:
    R = pd.DataFrame(rows); print("===== M3 breakdown, baseline vs short-rule runs"); print(R.to_string(index=False))
    R.to_csv(f"{sys.argv[1]}/m3_summary.csv", index=False)
P
fi
echo "PHASE2 REPEATS DONE (outputs in $WORK/$OUT)"
