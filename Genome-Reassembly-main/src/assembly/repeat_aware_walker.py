"""
repeat_aware_walker.py

Build contigs by walking the BCALM unitig graph, so that the effect of repeat
knowledge on assembly can be measured.

All modes use the same walk: start from a seed unitig, extend to the right and to
the left, and at every fork follow the neighbour with the highest k-mer coverage.
The only difference between the modes is which neighbours are allowed:

  greedy : every neighbour is allowed (baseline, no repeat information)
  pred   : neighbours predicted to be repeats (prob >= --thr) are NOT walked into
  oracle : neighbours whose TRUE label is repeat are not walked into (upper bound;
           uses reference-derived labels, so it is only a diagnostic, never a method)

In pred/oracle modes repeat unitigs are written out as separate single-unitig
contigs (nothing is thrown away), so the total assembled length stays comparable.

Orientation matters, so this reads the BCALM FASTA (oriented links L:+:id:+ and
sequences), not edges.csv.

Usage
  python repeat_aware_walker.py --unitigs reads21.unitigs.fa --preds cv_results/graph_21x_cv_all_preds.csv \
         --mode pred --thr 0.5 --out contigs_pred05.fa
  python repeat_aware_walker.py --unitigs reads21.unitigs.fa --preds cv_results/graph_21x_cv_all_preds.csv --mode greedy --out contigs_greedy.fa

Needs: numpy, pandas
"""
import argparse
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

COMP = str.maketrans("ACGTacgtN", "TGCAtgcaN")


def revcomp(s):
    return s.translate(COMP)[::-1]


def flip(o):
    return "-" if o == "+" else "+"


def parse(path):
    seq, km, out = {}, {}, defaultdict(set)
    cur, buf = None, []

    def close():
        if cur is not None:
            seq[cur] = "".join(buf)

    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                close()
                parts = line[1:].split()
                cur, buf = int(parts[0]), []
                km[cur] = 1.0
                for tok in parts[1:]:
                    if tok.startswith("km:f:"):
                        km[cur] = float(tok[5:])
                    elif tok.startswith("L:"):
                        _, su, v, sv = tok.split(":")
                        v = int(v)
                        out[(cur, su)].add((v, sv))
                        out[(v, flip(sv))].add((cur, flip(su)))   # the same link seen from the other end
            else:
                buf.append(line.strip())
    close()
    return seq, km, out


def oriented_seq(seq, node, o):
    return seq[node] if o == "+" else revcomp(seq[node])


def extend(start, out, km, used, allowed, join_ok=None, mutual=False):
    """Walk from the oriented node `start`, return the list of oriented nodes AFTER it.
    join_ok(here, cand) can veto a join; mutual=True also requires `here` to be the best
    predecessor of the chosen successor (classic mutual-best-neighbour rule)."""
    path, here = [], start
    local = {start[0]}
    while True:
        cands = [c for c in out.get(here, ()) if c[0] not in used and c[0] not in local and allowed(c[0])
                 and (join_ok is None or join_ok(here, c))]
        if not cands:
            return path
        nxt = max(cands, key=lambda c: (km[c[0]], -c[0]))
        if mutual:
            preds = [p[0] for p in out.get((nxt[0], flip(nxt[1])), ())]
            if preds and max(preds, key=lambda n: (km[n], -n)) != here[0]:
                return path
        path.append(nxt)
        local.add(nxt[0])
        here = nxt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unitigs", required=True, help="BCALM unitig FASTA")
    ap.add_argument("--preds", default="", help="cv preds CSV (id, prob, label); needed for pred/oracle")
    ap.add_argument("--mode", choices=["greedy", "pred", "oracle", "cov", "random", "mutual", "covratio", "heuristic", "edge"], default="greedy")
    ap.add_argument("--n-block", type=int, default=0,
                    help="cov/random only: how many nodes to block (match the model's count)")
    ap.add_argument("--thr", type=float, default=0.5, help="prob >= thr counts as repeat (pred mode)")
    ap.add_argument("--min-len", type=int, default=0,
                    help="unitigs shorter than this are never blocked as repeats (the model was only "
                         "trained on unitigs >= 64 bp, so use 64 to avoid trusting it on short ones)")
    ap.add_argument("--with-heuristic", action="store_true",
                    help="pred/oracle/cov/random: ALSO apply mutual-best + coverage-ratio joining rules")
    ap.add_argument("--cov-ratio", type=float, default=2.0,
                    help="covratio/heuristic: only join two unitigs whose k-mer coverages are within this factor")
    ap.add_argument("--seed", type=int, default=0, help="random mode: seed for the random choice of blocked nodes")
    ap.add_argument("--edge-scores", default="", help="edge mode: CSV a,oa,b,ob,score from edge_model.py")
    ap.add_argument("--edge-thr", type=float, default=0.5, help="edge mode: refuse a join whose score is below this")
    ap.add_argument("--support", default="", help="CSV from read_support_features.py: refuse a join whose junction read count c32 is below max(--support-min, --support-frac * min coverage of the two unitigs)")
    ap.add_argument("--support-frac", type=float, default=0.1)
    ap.add_argument("--support-col", choices=["c32", "ctx"], default="c32",
                    help="ctx: where the long-context window exists (ctx_level > 0) test c_ctx, the reads crossing the join WITH flanking sequence "
                         "on both sides, instead of the junction 32-mer alone (needed on cleaned graphs, where wrong joins are real repeat junctions "
                         "that reads cross at 32 bp)")
    ap.add_argument("--support-min", type=int, default=1)
    ap.add_argument("--paths", default="", help="also write each contig as a list of oriented unitigs (for join_accuracy.py)")
    ap.add_argument("--hard-thr", type=float, default=0.0,
                    help="soft mode (pred + --support): only nodes with prob >= hard-thr are blocked; nodes in [--thr, hard-thr) "
                         "may be walked, but only across joins with c32 >= max(support-min, --soft-frac x min coverage)")
    ap.add_argument("--soft-frac", type=float, default=0.5)
    ap.add_argument("--decision-only", action="store_true",
                    help="pred mode: block a flagged unitig only if one of its links sits at a junction (this end, or a neighbour's end facing it "
                         "has >1 alternative); flagged unitigs in a purely linear chain are left walkable (blocking them breaks contigs without preventing any wrong choice)")
    ap.add_argument("--short-rule", type=float, default=0.0, metavar="R",
                    help="M3, pred/oracle only (default 0 = off). A unitig shorter than --min-len (never scored by the model) is blocked "
                         "if (a) BOTH ends have >= 1 neighbour and its k-mer coverage km exceeds R x km of EVERY neighbour on both ends "
                         "(a short collapsed repeat between unique flanks), or (b) its degree (oriented links at its + end plus its - end) "
                         "exceeds --short-deg. Graph quantities only (km, links); no reference information")
    ap.add_argument("--short-deg", type=int, default=2,
                    help="--short-rule part (b): block a short unitig whose degree is > this (default 2; a large value disables (b))")
    ap.add_argument("--k", type=int, default=31)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode in ("pred", "oracle") and args.min_len == 0:
        print("WARNING: --mode %s uses classifier predictions but --min-len is 0, so unitigs shorter than the 64 bp the model was "
              "trained on can be blocked; every driver passes --min-len 64" % args.mode, file=sys.stderr, flush=True)
    if args.short_rule > 0 and args.mode not in ("pred", "oracle"):
        print("WARNING: --short-rule only acts in --mode pred/oracle; ignored in mode %s" % args.mode, file=sys.stderr, flush=True)

    seq, km, out = parse(args.unitigs)
    ids = np.array(sorted(seq))
    print(f"{len(ids):,} unitigs, {sum(len(v) for v in out.values()) // 2:,} oriented links")

    is_rep = defaultdict(bool)
    soft_nodes = set()
    if args.mode in ("cov", "random"):
        # control baselines that block the same NUMBER of nodes as the model, chosen differently:
        #   cov    = the nodes with the highest k-mer coverage (the usual frequency heuristic)
        #   random = random nodes
        if args.n_block <= 0:
            raise SystemExit("--n-block is required for cov/random (use the number of repeats the model blocked)")
        cand = [n for n in seq if len(seq[n]) >= max(args.min_len, 1)]
        if args.mode == "cov":
            cand.sort(key=lambda n: (-km[n], n))
            chosen = cand[:args.n_block]
        else:
            chosen = np.random.default_rng(args.seed).choice(cand, size=min(args.n_block, len(cand)), replace=False).tolist()
        for n in chosen:
            is_rep[n] = True
        print(f"{len(chosen):,} nodes blocked ({args.mode}, from {len(cand):,} candidates >= {args.min_len} bp)")
    elif args.mode in ("pred", "oracle"):
        p = pd.read_csv(args.preds)
        if args.mode == "pred":
            rep = p.prob.values >= args.thr
        else:  # oracle: true label where known, otherwise the prediction
            rep = np.where(p.label.values >= 0, p.label.values == 1, p.prob.values >= args.thr)
        is_rep.update(dict(zip(p.id.values.tolist(), rep.tolist())))
        if args.hard_thr > 0:    # soft mode: only very confident repeats are hard-blocked
            hard = p.prob.values >= args.hard_thr
            for i, r, h in zip(p.id.values.tolist(), rep.tolist(), hard.tolist()):
                if r and not h:
                    soft_nodes.add(i)
                    is_rep[i] = False
            print(f"soft mode: {len(soft_nodes):,} flagged nodes walkable under strict read support (hard-thr {args.hard_thr})")
        if args.min_len > 0:   # the classifier is only trained/validated on unitigs >= min_len
            for n in list(is_rep):
                if is_rep[n] and len(seq[n]) < args.min_len:
                    is_rep[n] = False
        print(f"{sum(is_rep.values()):,} nodes treated as repeats ({args.mode}, min-len {args.min_len})")
        if args.short_rule > 0:   # M3: rule branch for the short unitigs the model never sees (off by default)
            R_s, n_cov, n_deg = args.short_rule, 0, 0
            for n in seq:
                if len(seq[n]) >= args.min_len:
                    continue
                nb_p, nb_m = out.get((n, "+"), ()), out.get((n, "-"), ())
                by_cov = bool(nb_p) and bool(nb_m) and all(km[n] > R_s * km[v] for v, _ in nb_p) \
                    and all(km[n] > R_s * km[v] for v, _ in nb_m)
                by_deg = len(nb_p) + len(nb_m) > args.short_deg
                if by_cov or by_deg:
                    is_rep[n] = True
                    n_cov += by_cov
                    n_deg += by_deg and not by_cov
            print(f"short-rule R={R_s:g}: {n_cov + n_deg:,} unitigs < {args.min_len} bp blocked "
                  f"({n_cov:,} by coverage ratio to both sides, {n_deg:,} more by degree > {args.short_deg})")
            if args.min_len <= 0:
                print("WARNING: --short-rule acts only on unitigs shorter than --min-len, which is 0: it blocks nothing",
                      file=sys.stderr, flush=True)

    if args.decision_only and args.mode in ("pred", "oracle"):
        def at_junction(n):
            for o in "+-":
                nb = out.get((n, o), ())
                if len(nb) > 1:
                    return True
                for v, sv in nb:
                    if len(out.get((v, flip(sv)), ())) > 1:
                        return True
            return False
        freed = [n for n, r in list(is_rep.items()) if r and not at_junction(n)]
        for n in freed:
            is_rep[n] = False
        print(f"decision-only: {len(freed):,} flagged unitigs in linear chains left walkable")
    allowed = (lambda n: not is_rep[n]) if args.mode in ("pred", "oracle", "cov", "random") else (lambda n: True)
    use_ratio = args.mode in ("covratio", "heuristic") or args.with_heuristic
    mutual = args.mode in ("mutual", "heuristic") or args.with_heuristic
    R = args.cov_ratio
    join_ok = (lambda a, c: (1.0 / R) <= (km[c[0]] + 1e-9) / (km[a[0]] + 1e-9) <= R) if use_ratio else None
    if args.mode == "edge" and not args.edge_scores:
        raise SystemExit("--edge-scores is required for edge mode")
    if args.edge_scores:   # works on top of any mode (e.g. pred + edge veto + rules)
        E = pd.read_csv(args.edge_scores)
        edge = {(int(x), o1, int(y), o2): sc for x, o1, y, o2, sc in zip(E.a, E.oa, E.b, E.ob, E.score)}
        base_ok = join_ok
        thr = args.edge_thr
        print(f"{len(edge):,} scored joins; refusing those with score < {thr}")

        def join_ok(here, cand, _b=base_ok):
            s_ = edge.get((here[0], here[1], cand[0], cand[1]))
            if s_ is not None and s_ < thr:
                return False
            return True if _b is None else _b(here, cand)
    if args.support:
        Sp = pd.read_csv(args.support, usecols=["a", "oa", "b", "ob", "c32", "c_ctx", "ctx_level"])
        if args.support_col == "ctx":
            cc = np.where(Sp.ctx_level.values > 0, Sp.c_ctx.values, Sp.c32.values)
        else:
            cc = Sp.c32.values
        sup = {(int(x), o1, int(y), o2): c for x, o1, y, o2, c in zip(Sp.a, Sp.oa, Sp.b, Sp.ob, cc)}
        sfrac, smin = args.support_frac, args.support_min
        print(f"{len(sup):,} joins with read support; refusing c32 < max({smin}, {sfrac} x min coverage)")
        base_ok2 = join_ok

        def join_ok(here, cand, _b=base_ok2):
            c_ = sup.get((here[0], here[1], cand[0], cand[1]))
            fr = args.soft_frac if (here[0] in soft_nodes or cand[0] in soft_nodes) else sfrac
            if c_ is not None and c_ < max(smin, fr * min(km[here[0]], km[cand[0]])):
                return False
            return True if _b is None else _b(here, cand)
    order = sorted(ids.tolist(), key=lambda n: (-len(seq[n]), n))
    used = set()
    contigs, n_joins, paths = [], 0, []
    ov = args.k - 1
    for s in order:
        if s in used:
            continue
        used.add(s)
        if not allowed(s):          # repeat unitig: its own contig
            contigs.append(seq[s])
            paths.append([(s, "+")])
            continue
        right = extend((s, "+"), out, km, used, allowed, join_ok, mutual)
        used.update(n for n, _ in right)
        left = extend((s, "-"), out, km, used, allowed, join_ok, mutual)
        used.update(n for n, _ in left)
        # left walk is the reverse strand: flip and reverse it to read 5'->3'
        full = [(n, flip(o)) for n, o in reversed(left)] + [(s, "+")] + right
        sq = oriented_seq(seq, *full[0])
        for n, o in full[1:]:
            sq += oriented_seq(seq, n, o)[ov:]
        n_joins += len(full) - 1
        contigs.append(sq)
        paths.append(full)

    with open(args.out, "w") as f:
        for i, c in enumerate(contigs):
            f.write(f">contig_{i} len={len(c)}\n{c}\n")
    if args.paths:
        with open(args.paths, "w") as f:
            for p in paths:
                f.write(" ".join(f"{n}{o}" for n, o in p) + "\n")
    lens = np.sort(np.array([len(c) for c in contigs]))[::-1]
    tot = int(lens.sum())
    n50 = int(lens[np.searchsorted(np.cumsum(lens), tot / 2)])
    print(f"mode {args.mode}: {len(contigs):,} contigs, {n_joins:,} joins, total {tot:,} bp, "
          f"N50 {n50:,}, longest {int(lens[0]):,}")
    l100 = lens[lens >= 100]   # QUAST-comparable: QUAST is run with --min-contig 100
    n50_100 = int(l100[np.searchsorted(np.cumsum(l100), l100.sum() / 2)]) if len(l100) else 0
    print(f"  contigs >= 100 bp: {len(l100):,}, total {int(l100.sum()):,} bp, N50 {n50_100:,} (QUAST --min-contig 100 convention)")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
