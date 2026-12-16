import os, pandas as pd
for d in ["tradeoff_indepth42","tradeoff_xfer42_raw","tradeoff_xfer42_norm","tradeoff_indepth7","tradeoff_xfer7_raw","tradeoff_xfer7_norm"]:
    f = f"{d}/quast/report.tsv"
    if not os.path.exists(f):
        print("\n==", d, "(not finished yet)"); continue
    r = pd.read_csv(f, sep="\t", index_col=0).T
    keep = [c for c in ["# misassemblies","N50","NGA50","Genome fraction (%)"] if c in r.columns]
    r = r[keep]
    print("\n==", d)
    print(r[r.index.str.startswith(("greedy","heuristic_t2","predh","pred_"))].to_string())
