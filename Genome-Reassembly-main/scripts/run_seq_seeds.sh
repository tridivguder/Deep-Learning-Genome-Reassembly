#!/bin/bash
for s in 1 2; do
  for c in mlp_seq sage_seq mlp_all sage_all; do
    if [ -f seq_results/graph_21x_${c}_seed${s}.json ]; then continue; fi
    python seq_composition_and_breakdown.py --graph-dir graph_21x --seed $s --configs $c --out-dir seq_results
  done
done
