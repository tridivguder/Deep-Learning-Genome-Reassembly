import pandas as pd, sys
from collections import defaultdict
names, seqs, buf = [], [], []
for line in open("../megahit_21x/final.contigs.fa"):
    if line.startswith(">"):
        if names: seqs.append("".join(buf))
        names.append(line[1:].split()[0]); buf = []
    else: buf.append(line.strip())
seqs.append("".join(buf))
C = pd.read_csv("candidates_scored.csv")
def write(path, sel):
    cm = defaultdict(list)
    for ci, p in zip(C.contig[sel], C.pos[sel]): cm[int(ci)].append(int(p))
    n = 0
    with open(path, "w") as o:
        for ci, s in enumerate(seqs):
            pts = [0] + sorted(set(p for p in cm.get(ci, []) if 0 < p < len(s))) + [len(s)]; n += len(pts) - 2
            for k in range(len(pts) - 1): o.write(f">{names[ci]}_p{k}\n{s[pts[k]:pts[k+1]]}\n")
    print(path, n, "cuts", flush=True)
for t in (0.3, 0.5, 0.7): write(f"mlcut_t{t}.fa", (C.prob >= t).values)
write("oracle_cand_cut.fa", (C.label == 1).values)
