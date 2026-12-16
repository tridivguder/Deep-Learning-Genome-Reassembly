import pandas as pd
def read(p):
    d={}; k=None
    for l in open(p):
        if l.startswith('>'): k=l[1:].split()[0]; d[k]=[]
        else: d[k].append(l.strip())
    return {k:''.join(v) for k,v in d.items()}
seq=read('megahit_42x/final.contigs.fa')
bad=set(pd.read_csv('metamic42/quast_default/contigs_reports/final-contigs.misassemblies.gff',sep='\t',comment='#',header=None)[0])
b=pd.read_csv('metamic_sweep/s6/misassembly_breakpoint.txt',sep='\t',index_col=0)
bp=dict(zip(b.contig,b.misassembly_breakpoint.astype(int)))
n=0
with open('metamic_sweep/full_oracle_sel.fa','w') as f:
    for k,s in seq.items():
        p=bp.get(k)
        if k in bad and p is not None and p>=1000 and len(s)-p>=1000:
            f.write(f">{k}_1\n{s[:p]}\n>{k}_2\n{s[p:]}\n"); n+=1
        else:
            f.write(f">{k}\n{s}\n")
print("contigs cut:", n, " oracle-misassembled contigs with a candidate breakpoint:", len(bad & set(bp)))
