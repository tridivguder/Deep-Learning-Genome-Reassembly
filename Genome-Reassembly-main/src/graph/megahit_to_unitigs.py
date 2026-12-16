"""megahit_to_unitigs.py -- turn MEGAHIT single-k (k = 31) contigs into the BCALM-style unitig FASTA the rest of the pipeline reads
(LN / KC / km tags and L:<strand>:<id>:<strand> links). Contigs of a single-k run overlap by k-1 = 30 bp at junctions, so links are found
by exact match of the oriented end 30-mer of one contig with the oriented start 30-mer of another.
usage: python megahit_to_unitigs.py --contigs megahit_k31_all/final.contigs.fa --out work_mega/mega31.unitigs.fa"""
import argparse, re
from collections import defaultdict
ap = argparse.ArgumentParser(); ap.add_argument("--contigs", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=31); a = ap.parse_args()
OV = a.k - 1
comp = str.maketrans("ACGTacgt", "TGCAtgca")
rc = lambda s: s.translate(comp)[::-1]
ids, seqs, multi = [], [], []
cur = None; buf = []
def close():
    if cur is not None: seqs.append("".join(buf).upper())
for line in open(a.contigs):
    if line.startswith(">"):
        close(); buf = []; cur = line
        m = re.search(r"multi=([\d.]+)", line); multi.append(float(m.group(1)) if m else 1.0)
        ids.append(len(ids))
    else: buf.append(line.strip())
close()
n = len(seqs); print(f"{n:,} contigs, {sum(map(len, seqs)):,} bp, shortest {min(map(len, seqs))}, longest {max(map(len, seqs)):,}")
start = defaultdict(list)           # oriented start 30-mer -> [(contig, strand)]
for i, s in enumerate(seqs):
    if len(s) < OV: continue
    start[s[:OV]].append((i, "+")); start[rc(s)[:OV]].append((i, "-"))
links = defaultdict(list); nl = 0
for i, s in enumerate(seqs):
    if len(s) < OV: continue
    for o, e in (("+", s[-OV:]), ("-", rc(s)[-OV:])):
        for j, p in start.get(e, ()):
            if j == i and p == o: continue
            links[i].append(f"L:{o}:{j}:{p}"); nl += 1
has = sum(1 for i in range(n) if links.get(i))
print(f"{nl:,} oriented links; contigs with >= 1 link: {has:,} ({has / n * 100:.1f}%)")
with open(a.out, "w") as f:
    for i, s in enumerate(seqs):
        kc = int(round(multi[i] * max(len(s) - OV, 1)))
        f.write(f">{i} LN:i:{len(s)} KC:i:{kc} km:f:{multi[i]:.3f} " + " ".join(links.get(i, [])) + f"\n{s}\n")
print("wrote", a.out)
