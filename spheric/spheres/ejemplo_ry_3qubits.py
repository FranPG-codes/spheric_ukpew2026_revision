import math, numpy as np, itertools
from spheres import qsimov_core as sdoki
from spheres._simplify import _Index, _eval
from spheres._codec import SCALE
n=3; U=math.pi/SCALE
s2=1/math.sqrt(2)
def ket(x1,x2,x3):          # índice doki: id k = bit k; qubit k+1 de la forma normal = id k
    return x1 | (x2<<1) | (x3<<2)
v=np.zeros(8)
# (|0⟩|0⟩|0⟩ + |1⟩|+⟩|+⟩)/√2 : q2 y q3 dependen solo de q1
for x2,x3 in itertools.product((0,1),(0,1)):
    v[ket(1,x2,x3)] += 0.5*s2
v[ket(0,0,0)] += s2
def ry_q1(v,a):
    c,s=math.cos(a/2),math.sin(a/2); w=np.zeros_like(v)
    for i in range(8):
        b=i&1
        w[i|1]+= (s if b==0 else c)*v[i] if True else 0
    w=np.zeros_like(v)
    for i in range(8):
        b=i&1; j0=i&~1; j1=i|1
        # RY = [[c,-s],[s,c]] : |0⟩→c|0⟩+s|1⟩ ; |1⟩→ -s|0⟩+c|1⟩
        if b==0: w[j0]+=c*v[i]; w[j1]+=s*v[i]
        else: w[j0]+=-s*v[i]; w[j1]+=c*v[i]
    return w
def show(v,title):
    r=sdoki.registry_new_data(n,v); d=r.nf; ix=_Index(d)
    print(title)
    print("  amplitudes:", {f"{(i>>0)&1}{(i>>1)&1}{(i>>2)&1}": round(float(v[i]),4) for i in range(8) if abs(v[i])>1e-12})
    for q in (1,2,3):
        sec=list(itertools.product((0,1),repeat=q-1))
        vals=[]
        for S in sec:
            th=ix.amp[q].get(frozenset(),0)
            for R,c in ix.amp[q].items():
                if R and all(S[r-1] for r in R): th+=c
            ph=ix.phase[q].get(frozenset(),0)
            for R,c in ix.phase[q].items():
                if R and all(S[r-1] for r in R): ph+=c
            vals.append(f"S={''.join(map(str,S)) or '∅'}: θ={math.degrees(th*U):.2f}° φ={math.degrees(math.remainder(ph*U,2*math.pi)):.0f}°")
        terms=[ "x"+"x".join(str(r) for r in sorted(R)) for R in ix.amp[q] if R]
        print(f"  qubit {q}: " + "; ".join(vals) + f"   | términos de θ: {terms or 'ninguno'}")
    print("  entradas:", len(d.ent_amp)+len(d.ent_phase)+len(d.sector_sign), dict(ent_amp=len(d.ent_amp),ent_phase=len(d.ent_phase),sector_sign=len(d.sector_sign)))
show(v,"ANTES")
show(ry_q1(v,math.pi/2),"DESPUÉS de RY(π/2) en el qubit 1")
