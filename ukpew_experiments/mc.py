import numpy as np, scipy.sparse as sp, json
from scipy.sparse.csgraph import connected_components
rng=np.random.default_rng(11)
def stat(N,M):
    a=rng.integers(0,N,M); b=(a+rng.integers(1,N,M))%N
    n,l=connected_components(sp.coo_matrix((np.ones(M),(a,b)),shape=(N,N)),directed=False)
    k=np.bincount(l).astype(float)
    return k.max(), np.sum(2*(2**k-k-1))
out={}
# feasibility curves
for N,reps in ((1000,400),(3000,300)):
    for al in np.round(np.arange(0.05,0.501,0.025),3):
        s=[stat(N,int(round(al*N))) for _ in range(reps)]
        out[f"curve_{N}_{al}"]=float(np.mean([e<=3e5 for _,e in s]))
# alpha_max table
for N,reps in ((1000,400),(3000,300),(10000,200),(30000,150),(100000,100)):
    best=None; p02=None
    for al in np.round(np.arange(0.10,0.36,0.01),2):
        p=np.mean([stat(N,int(round(al*N)))[1]<=3e5 for _ in range(reps)])
        if abs(al-0.2)<1e-9: p02=p
        if p>=0.95: best=al
    out[f"amax_{N}"]=best; out[f"p02_{N}"]=float(p02)
    print(N,best,p02,flush=True)
json.dump(out,open('mc.json','w'),indent=0)
for k,v in out.items():
    if k.startswith('curve'): print(k,v)
