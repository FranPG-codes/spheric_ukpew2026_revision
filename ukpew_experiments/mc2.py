import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
rng=np.random.default_rng(5)
def cmax(N,M):
    a=rng.integers(0,N,M); b=(a+rng.integers(1,N,M))%N
    n,l=connected_components(sp.coo_matrix((np.ones(M),(a,b)),shape=(N,N)),directed=False)
    return np.bincount(l).max()
for N,reps in ((1000,400),(3000,300),(10000,200),(30000,150),(100000,100)):
    best=None
    for al in np.round(np.arange(0.10,0.36,0.01),2):
        c=[cmax(N,int(round(al*N))) for _ in range(reps)]
        p=np.mean([x<=17 for x in c])
        if abs(al-0.2)<1e-9: p02=p; med=np.median(c)
        if p>=0.95: best=al
    print(N,'amax(C<=17)',best,'P(0.2)',p02,'median Cmax at 0.2',med,flush=True)
