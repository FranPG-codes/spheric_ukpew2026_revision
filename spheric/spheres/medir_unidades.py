"""medir_unidades.py — Diferencias de θ y φ, en unidades de la codificación (π/2^31), entre doki convertido a esferas y Spheric A/B.  Uso: python -m spheres.medir_unidades N semillas cnot|ry"""
import math, sys, numpy as np, doki
from spheres import qsimov_core as sdoki, _swap
from spheres.test_cnot_aleatorio import *
from spheres.test_cnot_ry import ry
from spheres._simplify import _Index, _eval
from spheres._codec import SCALE
n=int(sys.argv[1]); seeds=int(sys.argv[2]); withry=sys.argv[3]=="ry"
def units(a,b,v,minp=0.0):
    ia,ib=_Index(a.nf),_Index(b.nf); dt=dp=0; p=(np.abs(v)**2).reshape([2]*n); ax_of={sdoki._q(n-1-ax,n):ax for ax in range(n)}
    for i in range(1,n+1):
        V=set()
        for ix in (ia,ib):
            for f in ("amp","phase","sign"): V|=ix.support(f,i)
        vs=sorted(V); m=len(vs); pos={x:1<<(m-1-k) for k,x in enumerate(vs)}
        keep=[ax_of[q] for q in vs]; other=tuple(x for x in range(n) if x not in keep)
        marg=p.sum(axis=other) if other else p
        marg=np.transpose(marg,np.argsort(np.argsort(keep))).reshape(-1) if m else np.array([1.0])
        ta=_eval(ia.amp[i],pos,m); tb=_eval(ib.amp[i],pos,m)
        d=np.abs(((ta-tb+SCALE)%(2*SCALE))-SCALE); sel=marg>minp
        if sel.any(): dt=max(dt,int(d[sel].max()))
        s=np.abs(np.sin(ta*math.pi/SCALE))
        d=np.abs(((_eval(ia.phase[i],pos,m)-_eval(ib.phase[i],pos,m)+SCALE)%(2*SCALE))-SCALE); sel=(marg>minp)&(s>1e-3)
        if sel.any(): dp=max(dp,int(d[sel].max()))
    return dt,dp
R={}
for seed in range(seeds):
    rng=np.random.default_rng(seed); th,ph=random_spheres(n,rng); ops=cnot_sequence(n,20,rng); al=rng.uniform(-math.pi,math.pi,n)
    rd=doki.registry_new_data(n,list(product_vector(th,ph)),False); gx=doki.gate_new(1,X.tolist(),False)
    for c,t in ops: rd=doki.registry_apply(rd,gx,[t],{c},set(),-1,False)
    if withry:
        for k in range(n): rd=doki.registry_apply(rd,doki.gate_new(1,ry(al[k]).tolist(),False),[k],set(),set(),-1,False)
    v=np.array([doki.registry_get(rd,i,False,False) for i in range(1<<n)])
    regs={}
    for name,h in (("B",False),("A",True)):
        _swap.ENABLED_H=h; r=spheric_from_spheres(th,ph)
        for c,t in ops: r=sdoki.registry_apply(r,X,[t],{c},set(),-1,False)
        if withry:
            for k in range(n): r=sdoki.registry_apply(r,ry(al[k]),[k],set(),set(),-1,False)
        regs[name]=r
    e=sdoki.registry_new_data(n,v)
    for lab,(a,b) in (("doki-B",(e,regs["B"])),("doki-A",(e,regs["A"])),("A-B",(regs["A"],regs["B"]))):
        for mp in (0.0,1e-9):
            dt,dp=units(a,b,v,mp); k=(lab,mp); R.setdefault(k,[]).append((dt,dp))
print(f"N={n} {'CNOT+RY' if withry else 'CNOT'} {seeds} semillas INT_MOEBIUS={__import__('spheres._engine',fromlist=['x']).INT_MOEBIUS}")
for (lab,mp),v in sorted(R.items()):
    print(f"  {lab:7s} sectores P>{mp:.0e}: Δθ máx {max(x[0] for x in v)} u, Δφ máx {max(x[1] for x in v)} u")
