"""frontier_summary.py -- misassemblies vs N50 per classifier, and misassemblies interpolated at matched N50 (log-linear within each model's range)."""
import argparse, csv, re
import numpy as np
def _common(mod):   # E7: src/common/<mod>.py of this repo, found via realpath (works through the ~/work symlinks); None -> local copy
    import importlib, os as _o, sys as _s
    if _o.environ.get("DL_NO_COMMON"): return None   # DL_NO_COMMON=1 forces the local copy (used by the identical-output checks)
    src = _o.path.dirname(_o.path.dirname(_o.path.realpath(__file__)))
    _s.path.insert(0, src)
    try:
        m = importlib.import_module("common." + mod)
        ok = _o.path.normcase(_o.path.dirname(_o.path.realpath(m.__file__))) == _o.path.normcase(_o.path.join(src, "common"))
        return m if ok else None
    except Exception:
        return None
    finally:
        if src in _s.path: _s.path.remove(src)
ap = argparse.ArgumentParser(); ap.add_argument("--report", required=True); ap.add_argument("--out", default=".")
ap.add_argument("--grid", default="", help="N50 grid for the matched-N50 table: comma list (e.g. 7000,8000,9000) or 'auto' = 8 log-spaced "
                "points over the overlap of all models' N50 ranges. Default: 1000,1100,...,1500 (the 42x walker grid)")
a = ap.parse_args()
def parse_thr(s):
    """threshold tag -> float. With a dot it is taken literally (0.5 -> 0.5); without one a decimal point goes after the first digit
    (05 -> 0.5, 035 -> 0.35, 15 -> 1.5, 1 -> 1.0)."""
    if "." in s or len(s) < 2: return float(s)
    return float(s[0] + "." + s[1:])
_qt = _common("quast_tsv")
if _qt is not None:
    names, rows = _qt.by_metric(a.report)
else:   # local copy (same output; tests/test_common.py)
    r = list(csv.reader(open(a.report), delimiter="\t")); names = r[0][1:]
    rows = {x[0]: dict(zip(names, x[1:])) for x in r[1:]}
num = lambda s: float(s.replace(",", ""))
by = {}
for n in names:
    m = re.match(r"(\w+?)_t([\d.]+)$", n)
    if m: by.setdefault(m.group(1), []).append((parse_thr(m.group(2)), num(rows["N50"][n]), num(rows["# misassemblies"][n]), num(rows["NGA50"][n])))
print("model  thr   N50  misassemblies  NGA50")
for m, v in by.items():
    for t, n50, mis, ng in sorted(v): print(f"{m:<8} {t:<5} {n50:>5.0f} {mis:>7.0f} {ng:>7.0f}")
grid = [1000, 1100, 1200, 1300, 1400, 1500]
if a.grid.strip().lower() == "auto":
    if not by: raise SystemExit("--grid auto: no <model>_t<thr> columns found in the report")
    lo = max(min(p[1] for p in v) for v in by.values()); hi = min(max(p[1] for p in v) for v in by.values())
    if not lo < hi: raise SystemExit(f"--grid auto: the models' N50 ranges do not overlap (overlap would be {lo:.0f}..{hi:.0f}); pass --grid explicitly")
    grid = sorted(set(int(round(g)) for g in np.geomspace(lo, hi, 8)))
    grid = [min(max(g, int(np.ceil(lo))), int(np.floor(hi))) for g in grid]
    print(f"\n--grid auto: {len(grid)} log-spaced N50 points over the common range {lo:.0f}..{hi:.0f}: {grid}")
elif a.grid.strip():
    grid = [float(x) for x in a.grid.split(",") if x.strip()]
    grid = [int(g) if g == int(g) else g for g in grid]
print("\nmisassemblies interpolated at matched N50 ('-' = outside the model's range):")
print("N50   " + "  ".join(f"{m:>8}" for m in by))
tab = {}
for m, v in by.items():
    v = sorted(v, key=lambda x: x[1]); x = np.array([p[1] for p in v]); y = np.log(np.array([max(p[2], 1) for p in v]))
    tab[m] = {g: (float(np.exp(np.interp(g, x, y))) if x.min() <= g <= x.max() else None) for g in grid}
for g in grid:
    print(f"{g:<5} " + "  ".join(f"{(f'{tab[m][g]:.0f}' if tab[m][g] else '-'):>8}" for m in by))
import csv as _c
with open(f"{a.out}/frontier_table.csv", "w") as f:
    w = _c.writer(f); w.writerow(["model", "threshold", "N50", "misassemblies", "NGA50"])
    for m, v in by.items():
        for t, n50, mis, ng in sorted(v): w.writerow([m, t, int(n50), int(mis), int(ng)])
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 4.2))
    for m, v in by.items():
        v = sorted(v, key=lambda x: x[1]); plt.plot([p[1] for p in v], [p[2] for p in v], "o-", label=m, ms=4)
    plt.yscale("log"); plt.xlabel("N50 (bp)"); plt.ylabel("misassemblies (QUAST)"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(f"{a.out}/frontier.png", dpi=200); print("wrote frontier.png")
except Exception as e: print(f"plot skipped: {type(e).__name__}: {e}")
