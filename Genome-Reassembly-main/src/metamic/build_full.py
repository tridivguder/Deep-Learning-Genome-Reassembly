import sys
orig, corr, out = sys.argv[1:4]
def read(p):
    d={}; k=None
    for l in open(p):
        if l.startswith('>'):
            k=l[1:].split()[0]; d[k]=[l]
        else: d[k].append(l)
    return d
o=read(orig); c=read(corr)
parents={k for k in o if k+'_1' in c}
add=[k for k in o if k not in c and k not in parents]
with open(out,'w') as f:
    for k in c: f.writelines(c[k])
    for k in add: f.writelines(o[k])
print(out, "split parents", len(parents), "contigs", len(c)+len(add))
