#!/bin/bash
# run_42x_assembly.sh -- 42x chr14 assemblies + QUAST. Run in ~/work (gnn env), inside tmux.
# Works in two phases with the SAME command; existing assemblies are kept (FORCE=1 rebuilds):
#   phase A (no predictions needed): greedy, mutual-best, rules (mutual + coverage ratio 2), greedy + support, rules + support
#   phase B (after the Colab CV run; put graph_42x_cvs_base_preds.csv into cv_results/): model blocking, model + rules,
#           model + rules + support at thr 0.5 / 0.7 / 0.9 (+ model only 0.5)
# Usage: ./run_42x_assembly.sh [preds.csv]     default preds: cv_results/graph_42x_cvs_base_preds.csv
set -e
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; G=genome.fasta; D=${OUT:-assembly_42x}
P=${1:-cv_results/graph_42x_cvs_base_preds.csv}
mkdir -p $D
W="python repeat_aware_walker.py --unitigs $U"
b() { n=$1; shift
  if [ -s $D/$n.fa ] && [ -z "$FORCE" ]; then echo "== $n (exists)"; return; fi
  echo "== $n"; $W "$@" --out $D/$n.fa --paths $D/$n.paths | tail -2 | head -1; }
b greedy --mode greedy
b mutual --mode mutual
b rules --mode heuristic --cov-ratio 2
b sup0 --mode greedy --support $S --support-frac 0
b rules_sup0 --mode heuristic --cov-ratio 2 --support $S --support-frac 0
if [ -s "$P" ]; then
  echo "predictions found: $P"
  b pred_t05 --preds $P --mode pred --thr 0.5 --min-len 64
  for t in 0.5 0.7 0.9; do tg=$(echo $t | tr -d .)
    b predh_t$tg --preds $P --mode pred --thr $t --min-len 64 --with-heuristic --cov-ratio 2
    b predhs_t$tg --preds $P --mode pred --thr $t --min-len 64 --with-heuristic --cov-ratio 2 --support $S --support-frac 0
  done
else
  echo "no predictions yet ($P): phase A only"
fi
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
cd $D/quast && column -t -s$'\t' report.tsv | grep -E "^(Assembly|# misassemblies|N50|NGA50|Genome fraction|Largest contig|# contigs  )"
echo ASSEMBLY42 DONE
