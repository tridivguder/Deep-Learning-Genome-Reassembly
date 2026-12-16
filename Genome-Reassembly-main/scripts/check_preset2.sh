#!/bin/bash
# SUPERSEDED: the preset search now lives in run_42x_labels.sh. Kept for reference.
# check_preset2.sh -- wider search for the minimap2 options that made unitigs21_vs_ref.paf. Run in ~/work (gnn env). ~2 min.
export PATH=$PATH:~/miniforge3/bin
minimap2 --version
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
n=$(wc -l < preset_ref.s); echo "existing lines in subset: $n"
best=""; bests=-1
for opts in "" "-x sr" "-k 15 -w 5" "-x sr -k 15" "-x sr -k 19" "-x sr -w 5" "-x sr -k 15 -w 5" "-x sr -k 17 -w 5" "-x sr -k 11" "-x sr -N 50" "-x sr -f 0.0002" "-x sr -n 1" "-x sr -m 10" "-x sr -s 20" "-x short" "-k 21 -w 11" "-x sr --frag=yes" "-x sr -c"; do
  minimap2 $opts -t 4 genome.fasta preset_sub.fa 2>/dev/null | cut -f1-12 | sort > preset_new.s
  same=$(comm -12 preset_ref.s preset_new.s | wc -l)
  echo "[$opts] : $(wc -l < preset_new.s) lines, $same identical (12 cols)"
  if [ $same -gt $bests ]; then bests=$same; best="$opts"; cp preset_new.s preset_best.s; fi
done
echo "best: [$best] $bests of $n"
echo "--- example lines only in the existing PAF (up to 4) / only in best:"
comm -23 preset_ref.s preset_best.s | head -4
echo "--- only in best:"
comm -13 preset_ref.s preset_best.s | head -4
rm -f preset_sub.fa preset_new.s preset_ref.s preset_best.s
