#!/bin/bash
# make_all.sh -- regenerate the results/ tables from SAVED intermediates (prediction CSVs, QUAST report.tsv files, JSON summaries,
# benchmark CSVs) by calling the existing aggregation scripts with their real CLIs (implementation_plan E7).
# It only orchestrates: it never assembles, never runs QUAST, never trains. A step whose inputs are missing is skipped with a message.
#
# Usage (from anywhere; python with numpy/pandas/scikit-learn, matplotlib for the figures, e.g. the quast env):
#   bash make_all.sh                         # WORK=~/work, writes to <repo>/results_regen/ and compares with results/
#   WORK=/mnt/d/DL/work OUT=results bash make_all.sh      # write straight into results/ (overwrites the tables there)
#   ONLY=metrics,paper bash make_all.sh      # only some steps; steps: metrics paper gnn seq assembly tradeoff frontier seeds parallel
# Env: WORK  folder holding the intermediates (the drivers in scripts/ run from ~/work; relative paths below are inside it)
#      OUT   output folder (default <repo>/results_regen; same sub-folders as results/: metrics paper assembly parallel)
#      PY    python executable (default python)
#      Input paths can be overridden one by one (see the variables in each step), e.g. CV21=..., FIXED_DIR=...
# Outputs that also exist in results/ are compared byte by byte at the end (figures are not compared).
# Paths marked (guess) are not written by any driver in scripts/; set the variable if your file is elsewhere.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK=${WORK:-$HOME/work}
OUT=${OUT:-$REPO/results_regen}
PY=${PY:-python}
ONLY=${ONLY:-}
E=$REPO/src/eval; M=$REPO/src/models; PAR=$REPO/src/parallel
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
mkdir -p "$OUT"/metrics "$OUT"/paper "$OUT"/assembly "$OUT"/parallel
OUT="$(cd "$OUT" && pwd)"
TMPD=$(mktemp -d); trap 'rm -rf "$TMPD"' EXIT
if [ -d "$WORK" ]; then cd "$WORK"; else echo "note: WORK=$WORK does not exist; only steps whose inputs are in the repo can run"; fi
echo "make_all: WORK=$PWD  OUT=$OUT"

SKIPPED=""; FAILED=""; DONE=""
want() { [ -z "$ONLY" ] || [[ ",$ONLY," == *",$1,"* ]]; }
# need STEP file...  -> 0 if all exist, else prints a SKIP line
need() { local s=$1; shift; local f; for f in "$@"; do
           [ -e "$f" ] || { echo "SKIP $s: missing $f"; SKIPPED="$SKIPPED $s"; return 1; }; done; }
run() { local s=$1; shift; echo "== $s"; "$@"; local rc=$?
        if [ $rc -eq 0 ]; then DONE="$DONE $s"; else echo "FAIL $s (exit $rc)"; FAILED="$FAILED $s"; fi; return $rc; }

# ---------------- metrics: full_metrics.py on held-out predictions -> results/metrics/*_table.csv ----------------
if want metrics; then
  CV21=${CV21:-cv_results/graph_21x_cv_all_preds.csv}; CV21MLP=${CV21MLP:-cv_results/graph_21x_cv_mlp_all_preds.csv}
  CV7=${CV7:-cv_results/graph_7x_cov70_cv_base_preds.csv}
  CV21CNN=${CV21CNN:-cv_results/graph_21x_cv_all_cnn_preds.csv}                      # (guess) GraphSAGE + CNN score, block CV
  FIXED_DIR=${FIXED_DIR:-gnn_preds}                                                  # run_fixed_preds.sh
  FIXED_CNN21=${FIXED_CNN21:-$FIXED_DIR/graph_21x_cnn_seed0_testpreds.csv}           # (guess) CNN, fixed test split
  G21=${G21:-graph_21x}; G7=${G7:-graph_7x_cov70}
  need metrics_21x "$CV21" "$CV21MLP" && run metrics_21x $PY "$M"/full_metrics.py --preds "$CV21" "$CV21MLP" --names GraphSAGE MLP --out "$OUT/metrics/metrics_21x"
  need metrics_7x "$CV7" && run metrics_7x $PY "$M"/full_metrics.py --preds "$CV7" --names "GraphSAGE (7x, base features)" --out "$OUT/metrics/metrics_7x"
  need metrics_cv_cnn "$CV21" "$CV21CNN" && run metrics_cv_cnn $PY "$M"/full_metrics.py --preds "$CV21" "$CV21CNN" --names GraphSAGE "GraphSAGE + CNN score" --out "$OUT/metrics/metrics_cv_cnn"
  for g in "21x:$G21" "7x:$G7"; do
    tag=${g%%:*}; gr=${g#*:}
    F=(); for m in mlp gcn sage gat; do F+=("$FIXED_DIR/${gr}_${m}_seed0_testpreds.csv"); done
    need metrics_fixed_$tag "${F[@]}" && run metrics_fixed_$tag $PY "$M"/full_metrics.py --preds "${F[@]}" --names MLP GCN GraphSAGE GAT --out "$OUT/metrics/metrics_fixed_$tag"
  done
  need metrics_fixed_21x_cnn "$FIXED_CNN21" && run metrics_fixed_21x_cnn $PY "$M"/full_metrics.py --preds "$FIXED_CNN21" --names CNN --out "$OUT/metrics/metrics_fixed_21x_cnn"
fi

# ---------------- paper: paper_confusion.py on the metric tables -> results/paper/paper_*_{extended.csv,extended.md,confusion.png} ----
if want paper; then
  # input tables: the ones just regenerated in $OUT/metrics if present, else the saved ones in results/metrics
  mt() { if [ -e "$OUT/metrics/$1" ]; then echo "$OUT/metrics/$1"; else echo "$REPO/results/metrics/$1"; fi; }
  pc() { local name=$1 title=$2; shift 2; local T=(); local t; for t in "$@"; do T+=("$(mt "$t")"); done
         need paper_$name "${T[@]}" && run paper_$name $PY "$E"/paper_confusion.py --tables "${T[@]}" --out "$OUT/paper/paper_$name" --title "$title"; }
  pc cv_21x "21x, genomic-block CV" metrics_21x_table.csv
  pc cv_7x "7x, genomic-block CV" metrics_7x_table.csv
  pc cv_cnn_21x "21x, genomic-block CV, CNN score" metrics_cv_cnn_table.csv
  pc fixed_21x "21x, fixed test split" metrics_fixed_21x_table.csv metrics_fixed_21x_cnn_table.csv
  pc fixed_7x "7x, fixed test split" metrics_fixed_7x_table.csv
fi

# ---------------- gnn / seq: seed tables from the JSON results -> results/paper/{results_table,seq_table,seq_table_breakdown}.csv -----
if want gnn; then
  GNN_RES=${GNN_RES:-gnn_results}
  need results_table "$GNN_RES" && run results_table $PY "$E"/aggregate_results.py --results-dir "$GNN_RES" --out "$OUT/paper/results_table.csv"
fi
if want seq; then
  SEQ_RES=${SEQ_RES:-seq_results}
  need seq_table "$SEQ_RES" && run seq_table $PY "$E"/aggregate_seq.py --results-dir "$SEQ_RES" --out "$OUT/paper/seq_table.csv"
fi

# ---------------- assembly tables from QUAST report.tsv files -> results/assembly/paper_assembly{,_42x}.{csv,md} ------------------
if want assembly; then
  CNN_REP=${CNN_REP:-$REPO/results/assembly/assembly_cnn_report.tsv}
  R21=(); for spec in "v2=tradeoff_v2/quast/report.tsv" "v2c=tradeoff_v2/quast_combo/report.tsv" "combo=combo_21x/quast/report.tsv" \
                      "edge=edge_21x/quast/report.tsv" "cnn=$CNN_REP"; do
    if [ -e "${spec#*=}" ]; then R21+=("$spec"); else echo "note paper_assembly: missing ${spec#*=} (its rows are skipped)"; fi
  done
  if [ ${#R21[@]} -gt 1 ] || { [ ${#R21[@]} -eq 1 ] && [[ ${R21[0]} != cnn=* ]]; }; then run paper_assembly $PY "$E"/make_assembly_table.py --report "${R21[@]}" --out "$OUT/assembly/paper_assembly"
  else echo "SKIP paper_assembly: no report.tsv from WORK found"; SKIPPED="$SKIPPED paper_assembly"; fi
  A42=${A42:-assembly_42x/quast/report.tsv}                                           # run_42x_assembly.sh
  need paper_assembly_42x "$A42" && run paper_assembly_42x $PY "$E"/make_assembly_table.py --set 42x --report "a=$A42" --out "$OUT/assembly/paper_assembly_42x"
fi

# ---------------- walker trade-off tables (summarize_tradeoff.py reads <dir>/quast/report.tsv + <dir>/joins.csv and writes into
# <dir>; it is run on a temporary copy so nothing in WORK is touched) -> $OUT/assembly/tradeoff_<dir>_table.csv -----------------
if want tradeoff; then
  for d in ${TRADEOFF_DIRS:-tradeoff tradeoff_s1 tradeoff_v2 tradeoff_mlp}; do
    if need tradeoff_$d "$d/quast/report.tsv" "$d/joins.csv"; then
      mkdir -p "$TMPD/$d/quast"; cp "$d/quast/report.tsv" "$TMPD/$d/quast/"; cp "$d/joins.csv" "$TMPD/$d/"
      run tradeoff_$d $PY "$E"/summarize_tradeoff.py --dir "$TMPD/$d" && cp "$TMPD/$d/tradeoff_table.csv" "$OUT/assembly/tradeoff_${d}_table.csv" \
        && { [ ! -e "$TMPD/$d/tradeoff.png" ] || cp "$TMPD/$d/tradeoff.png" "$OUT/assembly/tradeoff_${d}.png"; }
    fi
  done
fi

# ---------------- frontiers: frontier_summary.py (matched-N50 table) and frontier.py (V2 metric, bootstrap CIs) -------------------
if want frontier; then
  for spec in ${FRONTIER_DIRS:-assembly_42x_frontier:frontier_42x assembly_mega:frontier_mega}; do
    d=${spec%%:*}; tag=${spec#*:}
    need $tag "$d/quast/report.tsv" && mkdir -p "$OUT/assembly/$tag" && \
      run $tag $PY "$E"/frontier_summary.py --report "$d/quast/report.tsv" --out "$OUT/assembly/$tag"
  done
  # learned cuts vs metaMIC (run_phase1_corrector.sh step d); needs the cut FASTAs and QUAST's contigs_reports for the CIs
  P1=${P1:-phase1_corrector}; P1C=${P1C:-megahit_42x/final.contigs.fa}; BOOT=${BOOT:-1000}
  if need frontier_metric "$P1/quast/report.tsv" "$P1/fa" "$P1C"; then
    run frontier_metric $PY "$E"/frontier.py --report "$P1/quast/report.tsv" --methods mlcut,metamic,mh_raw --grid auto --fasta-dir "$P1/fa" \
        --parents "$P1C" --boot "$BOOT" --compare mlcut,metamic --out "$OUT/assembly/frontier_metric.csv"
  fi
fi

# ---------------- seed summaries (stdout / small CSVs) ----------------
if want seeds; then
  S42=${S42:-assembly_42x_seeds/quast/report.tsv}                                     # run_seed_assembly.sh
  need seed_assembly "$S42" && run seed_assembly bash -c '"$0" "$1" --report "$2" > "$3"' "$PY" "$E"/aggregate_seed_assembly.py "$S42" "$OUT/assembly/seed_assembly_42x.txt"
  SD=${SEEDS_DIR:-tradeoff_v2}                                                        # run_seeds.sh (aggregate_seeds.py writes into --dir: temp copy)
  if need seeds_summary "$SD/seeds/quast/report.tsv" "$SD/quast_combo/report.tsv" "$SD/seeds/joins_seeds.csv"; then
    mkdir -p "$TMPD/seeds/seeds/quast" "$TMPD/seeds/quast_combo"
    cp "$SD/seeds/quast/report.tsv" "$TMPD/seeds/seeds/quast/"; cp "$SD/quast_combo/report.tsv" "$TMPD/seeds/quast_combo/"
    cp "$SD/seeds/joins_seeds.csv" "$TMPD/seeds/seeds/"
    run seeds_summary $PY "$E"/aggregate_seeds.py --dir "$TMPD/seeds" && cp "$TMPD/seeds/seeds_summary.csv" "$OUT/assembly/seeds_summary.csv"
  fi
  CVS=${CV_SEEDS_DIR:-cv_results_seeds}                                               # colab_multiseed_cv.sh (A3)
  need cv_seeds "$CVS" && run cv_seeds $PY "$E"/aggregate_cv_seeds.py --cv-dir "$CVS" --out "$OUT/metrics/cv_seeds_A3"
fi

# ---------------- parallel k-mer counter: analyze_scaling.py -> results/parallel/*_summary.csv ----------------
if want parallel; then
  BENCH=${BENCH:-bench_results.csv}; KMC=${KMC:-$REPO/results/parallel/kmc_times.csv}
  need scaling "$BENCH" && run scaling $PY "$PAR"/analyze_scaling.py --results "$BENCH" --kmc "$KMC" --out-prefix "$OUT/parallel/scaling"
  DUP=${DUP:-$REPO/results/parallel/bench_dup_adjacent.csv}                          # input saved in results/
  need dup_adjacent "$DUP" && run dup_adjacent $PY "$PAR"/analyze_scaling.py --results "$DUP" --kmc "$TMPD/no_kmc.csv" --out-prefix "$OUT/parallel/dup_adjacent"
fi

# ---------------- compare with results/ ----------------
if [ "$OUT" != "$(cd "$REPO/results" 2>/dev/null && pwd)" ]; then
  echo; echo "== comparison with results/ (tables only)"
  (cd "$OUT" && find . -type f \( -name '*.csv' -o -name '*.md' -o -name '*.txt' \) | sort) | while read -r f; do
    f=${f#./}
    if [ -e "$REPO/results/$f" ]; then
      if cmp -s "$OUT/$f" "$REPO/results/$f"; then echo "IDENTICAL  $f"
      elif diff -q --strip-trailing-cr "$OUT/$f" "$REPO/results/$f" > /dev/null 2>&1; then echo "IDENTICAL  $f (except CRLF line ends: Windows python)"
      else echo "DIFFERS    $f"; fi
    else echo "new        $f (not in results/)"; fi
  done
fi
echo; echo "done:${DONE:- none}"; echo "skipped (inputs missing):${SKIPPED:- none}"; echo "failed:${FAILED:- none}"
[ -z "$FAILED" ]
