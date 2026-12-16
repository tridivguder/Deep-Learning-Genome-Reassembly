import re, sys, os, glob
ref = "genome.fasta"
def read_lengths(path):
    L, n = [], 0
    for line in open(path):
        if line.startswith(">"):
            if n: L.append(n)
            n = 0
        else:
            n += len(line.strip())
    if n: L.append(n)
    return L
def n50(L):
    L = sorted([x for x in L if x >= 100], reverse=True); tot = sum(L); acc = 0
    for x in L:
        acc += x
        if acc * 2 >= tot: return x
    return 0
refbases = sum(len(l.strip()) - l.upper().count("N") for l in open(ref) if not l.startswith(">"))
def num(pat, txt):
    m = re.search(pat, txt, re.M); return int(m.group(1)) if m else None
print(f"reference non-N bases: {refbases:,}")
for d in sys.argv[1:]:
    print("\n==", d)
    rows = []
    for f in sorted(glob.glob(f"{d}/*.fa")):
        name = os.path.basename(f)[:-3]
        so = f"{d}/quast/contigs_reports/contigs_report_{name}.stdout"
        if not os.path.exists(so): continue
        t = open(so).read()
        r, tr, inv, cov = (num(p, t) for p in (r"Relocations:\s*(\d+)", r"Translocations:\s*(\d+)", r"Inversions:\s*(\d+)", r"Covered Bases in Reference:\s*(\d+)"))
        if None in (r, tr, inv, cov):
            rows.append((name, None, None, None)); continue
        rows.append((name, r + tr + inv, n50(read_lengths(f)), 100.0 * cov / refbases))
    print(f"{'Assembly':<16}{'# misassemblies':>16}{'N50':>8}{'Genome fraction (%)':>22}")
    for name, m, n, g in rows:
        if m is None: print(f"{name:<16}{'(incomplete)':>16}")
        elif name.startswith(("greedy", "heuristic_t2", "pred")): print(f"{name:<16}{m:>16}{n:>8}{g:>22.3f}")
