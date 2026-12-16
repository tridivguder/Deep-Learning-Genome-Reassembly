#!/bin/bash
# Ceiling test for the end-multiplicity target: block the TRUE repeats under each definition (reference labels), rules + read support.
set -e
U=work42/reads42.unitigs.fa; S=link_support_42x.csv; G=genome.fasta; D=assembly_42x_oracle_end
P0=cv_results_42x70/graph_42x_cvs_base_preds.csv
mkdir -p $D
python - <<PY
import pandas as pd
L = pd.read_csv("graph_42x_endmult/nodes_labels.csv", low_memory=False)[["id","label"]]
P = pd.read_csv("$P0")[["id","prob"]]
d = L.merge(P, on="id", how="left")
d["prob"] = d["prob"].fillna(0.0)
pure = d.copy(); pure["prob"] = 0.0                       # unlabelled nodes are never blocked
pure.to_csv("$D/end_pure.csv", index=False)
d.to_csv("$D/end_mix.csv", index=False)                   # unlabelled nodes: old classifier decides (thr 0.5)
print("new-label repeats:", int((d.label==1).sum()), " old-classifier-flagged among new-unlabelled:", int(((d.label<0)&(d.prob>=0.5)).sum()))
PY
W="python repeat_aware_walker.py --unitigs $U --mode oracle --thr 0.5 --min-len 64 --with-heuristic --cov-ratio 2 --support $S --support-frac 0"
$W --preds $P0           --out $D/o_old.fa     | tail -2 | head -1
$W --preds $D/end_pure.csv --out $D/o_end.fa     | tail -2 | head -1
$W --preds $D/end_mix.csv  --out $D/o_endmix.fa  | tail -2 | head -1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate quast
rm -rf $D/quast
quast.py $D/*.fa -r "$G" --min-contig 100 --threads 4 --fast -o $D/quast > $D/quast_stdout.txt 2>&1
cd $D/quast && column -t -s$'\t' report.tsv | grep -E "^(Assembly|# misassemblies|N50|NGA50|Genome fraction)"
