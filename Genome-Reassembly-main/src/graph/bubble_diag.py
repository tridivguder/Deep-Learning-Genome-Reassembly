"""bubble_diag.py -- how many forks in the unitig graph are simple bubbles (parallel alleles that re-join) or tips, and does the current
coverage-ratio rule block them?   usage: python bubble_diag.py --unitigs work42/reads42.unitigs.fa"""
import argparse, sys
import numpy as np
sys.path.insert(0, ".")
from repeat_aware_walker import parse, flip

ap = argparse.ArgumentParser(); ap.add_argument("--unitigs", required=True); ap.add_argument("--ratio", type=float, default=2.0)
a = ap.parse_args()
seq, km, out = parse(a.unitigs)
forks = [(n, o) for (n, o), s in out.items() if len(s) >= 2]
print(f"{len(seq):,} unitigs; oriented ends with >= 2 successors (forks): {len(forks):,}")
kinds = {"simple_bubble": 0, "tip_fork": 0, "other": 0}
blocked_rule = 0; chosen_ratio = []; allele_len = []; sum_ratio = []
for (n, o) in forks:
    S = list(out[(n, o)])
    succ = [out.get(s, set()) for s in S]
    ends = [next(iter(x)) if len(x) == 1 else None for x in succ]
    if all(e is not None for e in ends) and len(set(ends)) == 1:
        kinds["simple_bubble"] += 1
        best = max(S, key=lambda c: km[c[0]])
        r = km[best[0]] / (km[n] + 1e-9); chosen_ratio.append(r)
        blocked_rule += (r < 1 / a.ratio) or (r > a.ratio)
        allele_len.append(np.mean([len(seq[v]) for v, _ in S]))
        sum_ratio.append(sum(km[v] for v, _ in S) / (km[n] + 1e-9))
    elif sum(1 for x in succ if len(x) == 0) >= 1 and sum(1 for x in succ if len(x) > 0) >= 1:
        kinds["tip_fork"] += 1
    else:
        kinds["other"] += 1
tot = len(forks)
for k, v in kinds.items(): print(f"  {k:<14} {v:>9,}  ({v / tot * 100:.1f}% of forks)")
if chosen_ratio:
    cr = np.array(chosen_ratio)
    print(f"simple bubbles: median allele length {np.median(allele_len):.0f} bp; best-allele / flank coverage ratio median {np.median(cr):.2f}, "
          f"p10 {np.percentile(cr, 10):.2f}, p90 {np.percentile(cr, 90):.2f}")
    print(f"  blocked by the coverage-ratio rule (ratio outside [1/{a.ratio}, {a.ratio}]): {blocked_rule:,} ({blocked_rule / len(cr) * 100:.1f}% of simple bubbles)")
    print(f"  sum of allele coverages / flank coverage: median {np.median(sum_ratio):.2f} (about 1 = a clean bubble)")
