import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
fai=pd.read_csv('megahit_42x/final.contigs.fa.fai',sep='\t',header=None,usecols=[0,1],names=['contig','len'])
g=pd.read_csv('metamic42/quast_default/contigs_reports/final-contigs.misassemblies.gff',sep='\t',comment='#',header=None,
              names=['contig','src','type','s','e','a','b','c','attr'])
g['pos']=(g.s+g.e)/2
g=g.merge(fai,on='contig')
g['bin']=pd.cut(g.len,[0,1000,5000,10**9],labels=['<1000','1000-4999','>=5000'],right=False)
fai['bin']=pd.cut(fai.len,[0,1000,5000,10**9],labels=['<1000','1000-4999','>=5000'],right=False)
print("== where the QUAST misassemblies are (original contigs)")
t=pd.DataFrame({'contigs':fai.bin.value_counts(),'misassemblies':g.bin.value_counts()}).loc[['<1000','1000-4999','>=5000']]
t['share_of_misassemblies_%']=(100*t.misassemblies/len(g)).round(1)
print(t.to_string())
s=pd.read_csv('metamic42/metaMIC_contig_score.txt',sep='\t')
mis=set(g.contig)
s['mis']=s.contig.isin(mis)
print("\n== contig score (pre-trained) on", len(s), "scored contigs;", int(s.mis.sum()), "have >=1 QUAST misassembly")
print("AUROC:", round(roc_auc_score(s.mis, s.metaMIC_contig_score),3))
for th in (0.8,0.7,0.6,0.5,0.4,0.3):
    f=s[s.metaMIC_contig_score>th]
    print(f"score>{th}: flagged {len(f):5d}  misassembled among flagged {100*f.mis.mean():5.1f}%  share of all misassembled contigs caught {100*f.mis.sum()/s.mis.sum():5.1f}%")
def bp_eval(path,tag):
    b=pd.read_csv(path,sep='\t',index_col=0)[['contig','misassembly_breakpoint']]
    gm=g[g.len>=5000]
    bd=b.groupby('contig')['misassembly_breakpoint'].apply(list).to_dict()
    gd=gm.groupby('contig')['pos'].apply(list).to_dict()
    print(f"\n== breakpoints {tag}: {len(b)} breakpoints in {b.contig.nunique()} contigs; {len(gm)} QUAST misassemblies in contigs >=5 kb")
    for tol in (100,500,1000):
        rec=np.mean([any(abs(p-x)<=tol for x in bd.get(c,[])) for c,p in zip(gm.contig,gm.pos)])
        pre=np.mean([any(abs(x-p)<=tol for p in gd.get(c,[])) for c,x in zip(b.contig,b.misassembly_breakpoint)])
        print(f"within {tol:4d} bp: recall of QUAST misassemblies {100*rec:5.1f}%   precision of metaMIC breakpoints {100*pre:5.1f}%")
bp_eval('metamic42/misassembly_breakpoint.txt','default')
bp_eval('metamic_sweep/s6/misassembly_breakpoint.txt','s6 (loosest)')
