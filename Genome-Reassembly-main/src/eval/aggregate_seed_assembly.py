import argparse, csv, re
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--report", required=True); a = ap.parse_args()
r = list(csv.reader(open(a.report), delimiter="\t")); names = r[0][1:]
rows = {x[0]: dict(zip(names, x[1:])) for x in r[1:]}
num = lambda s: float(s.replace(",", ""))
by = {}
for n in names:
    m = re.match(r"s(\d+)_t([\d.]+)$", n)
    if m: by.setdefault(m.group(2), []).append((int(m.group(1)), num(rows["# misassemblies"][n]), num(rows["N50"][n]), num(rows["NGA50"][n])))
print("thr  seeds  misassemblies (per seed -> mean +/- sd, CV%)   N50 mean +/- sd   NGA50 mean +/- sd")
for t, v in sorted(by.items()):
    v.sort(); m = np.array([x[1] for x in v]); n50 = np.array([x[2] for x in v]); ng = np.array([x[3] for x in v])
    sd = lambda z: z.std(ddof=1) if len(z) > 1 else float("nan")
    print(f"{t}  {len(v)}  {m.astype(int).tolist()} -> {m.mean():.0f} +/- {sd(m):.0f} ({100*sd(m)/m.mean():.0f}%)   "
          f"{n50.mean():.0f} +/- {sd(n50):.0f}   {ng.mean():.0f} +/- {sd(ng):.0f}")
