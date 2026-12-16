#!/bin/bash
# SUPERSEDED by check_preset2.sh and run_42x_labels.sh. Kept for reference.
# check_preset.sh -- which minimap2 preset produced unitigs21_vs_ref.paf? Re-aligns the first 30,000 unitigs and compares.
# Run in ~/work (gnn env, minimap2 on PATH). No arguments.
export PATH=$PATH:~/miniforge3/bin
python - <<'P'
n=0; out=open("preset_sub.fa","w"); keep=False; ids=set()
for l in open("reads21.unitigs.fa"):
    if l.startswith(">"):
        n+=1
        if n>30000: break
        ids.add(l[1:].split()[0])
    out.write(l)
out.close()
with open("preset_ref.txt","w") as f:
    for l in open("unitigs21_vs_ref.paf"):
        p=l.split("\t")
        if p[0] in ids: f.write("\t".join(p[:9])+"\n")
print(len(ids),"unitigs in test subset")
P
sort preset_ref.txt > preset_ref.s
echo "existing PAF lines for the subset: $(wc -l < preset_ref.txt)"
for opts in "-x sr" "-x sr -N 20" "-x asm5" "-x asm10" "-x asm20" "-x map-ont" "-x sr --secondary=no"; do
  minimap2 $opts -t 4 genome.fasta preset_sub.fa 2>/dev/null | cut -f1-9 | sort > preset_new.s
  same=$(comm -12 preset_ref.s preset_new.s | wc -l); new=$(wc -l < preset_new.s)
  echo "$opts : $new lines, $same identical to existing"
done
rm -f preset_sub.fa preset_ref.txt preset_ref.s preset_new.s
