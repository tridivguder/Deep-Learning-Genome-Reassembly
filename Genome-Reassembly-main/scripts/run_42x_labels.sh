#!/bin/bash
# run_42x_labels.sh -- step 2 of the 42x build (after run_42x_bcalm.sh): labels, graph files, link labels, read support.
# Run in ~/work inside tmux, gnn env. Output: work42/unitigs42_vs_ref.paf, graph_42x/, links_42x.csv, link_support_42x.csv
# The minimap2 options are searched so that the alignments of the first 30,000 21x unitigs are reproduced exactly
# (the labels need SECONDARY alignments: a unitig with >= 2 alignments is a repeat). The script stops if no option set
# reproduces >= 98% of the existing lines.
set -e
export PATH=$PATH:~/miniforge3/bin
U=work42/reads42.unitigs.fa
[ -s $U ] || { echo "missing $U (run run_42x_bcalm.sh first)"; exit 1; }
[ -x read_support ] || gcc -O3 -march=native -o read_support read_support.c 2>/dev/null
T=${THREADS:-$(nproc)}

echo "== 1/5 find the minimap2 options that reproduce the 21x alignments"
python - <<'P'
ids=set(); out=open("preset_sub.fa","w"); n=0
for l in open("reads21.unitigs.fa"):
    if l.startswith(">"):
        n+=1
        if n>30000: break
        ids.add(l[1:].split()[0])
    out.write(l)
out.close()
with open("preset_ref.s","w") as f:
    for l in open("unitigs21_vs_ref.paf"):
        p=l.split("\t")
        if p[0] in ids: f.write("\t".join(p[:12])+"\n")
P
sort -o preset_ref.s preset_ref.s
nref=$(wc -l < preset_ref.s)
best=""; bests=-1
for opts in "-x sr --secondary=yes" "-x sr --secondary=yes -N 50" "-x sr --secondary=yes -p 0.1" "-x sr --secondary=yes -p 0" "-x sr --secondary=yes -N 100 -p 0" "-x sr --secondary=yes -p 0.8" "-x sr --secondary=yes -f 0.0002" "-x sr --secondary=yes -N 5" "-x sr --secondary=yes -N 1000 -p 0"; do
  minimap2 $opts -t $T genome.fasta preset_sub.fa 2>/dev/null | cut -f1-12 | sort > preset_new.s
  same=$(comm -12 preset_ref.s preset_new.s | wc -l)
  echo "   [$opts] : $(wc -l < preset_new.s) lines, $same of $nref existing reproduced"
  if [ $same -gt $bests ]; then bests=$same; best="$opts"; fi
done
rm -f preset_sub.fa preset_new.s preset_ref.s
echo "   best: [$best] reproduced $bests of $nref"
if [ $((bests*100)) -lt $((nref*98)) ]; then
  echo "STOP: no option set reproduces >= 98% of the 21x alignments; do not use these labels. Paste this log."; exit 2
fi
echo "$best" > work42/preset.txt

echo "== 2/5 align 42x unitigs to the reference"
minimap2 $best -t $T genome.fasta $U > work42/unitigs42_vs_ref.paf 2> work42/minimap2.log
ls -lh work42/unitigs42_vs_ref.paf

echo "== 3/5 graph + labels (same defaults as 21x)"
python build_graph_and_labels.py --unitigs $U --paf work42/unitigs42_vs_ref.paf --rmsk rmsk_chr14.txt --out-dir graph_42x

echo "== 4/5 link labels"
python label_links.py --unitigs $U --paf work42/unitigs42_vs_ref.paf --out links_42x.csv

echo "== 5/5 read support (full library, both mates)"
if [ -s link_support_42x.csv ] && [ -z "$REDO_SUPPORT" ]; then
  echo "   link_support_42x.csv exists (independent of the labels): evaluating it against the new link labels"
  python - <<'P'
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
M = pd.read_csv("links_42x.csv").merge(pd.read_csv("link_support_42x.csv"), on=["a","oa","b","ob"], how="left")
M = M[M.label >= 0]; w = (M.label == 0).values
print(f"{len(M):,} labelled links ({int(w.sum()):,} wrong)")
for name, v in [("low junction support (-c32)", -M.c32.values.astype(float)), ("low support ratio", -M.support_ratio.values)]:
    print(f"{name:32s} AUROC {roc_auc_score(w, v):.3f}  AP(wrong) {average_precision_score(w, v):.3f}")
print("share of wrong joins with c32 = 0: %.1f%% | of correct: %.1f%%" % (100*(M.c32[M.label==0]==0).mean(), 100*(M.c32[M.label==1]==0).mean()))
P
else
  cat work42/frag_1.fastq work42/frag_2.fastq | python read_support_features.py --unitigs $U --reads - --links links_42x.csv --out link_support_42x.csv
fi
echo LABELS42 DONE
