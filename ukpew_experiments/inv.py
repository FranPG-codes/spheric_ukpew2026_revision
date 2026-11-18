import rp, numpy as np, math, sys
from spheres._codec import SCALE
N=int(sys.argv[1]); s=int(sys.argv[2])
th,ph,g,p=rp.make_circuit(N,0.2,'CX',s)
reg=rp.init_registry(N,th,ph)
for x in g: reg=rp.apply(reg,x)
for x in reversed(g): reg=rp.apply(reg,x,True)
nf=reg.nf
for name in ('ent_amp','ent_phase'):
    v=np.array([int(x) for x in getattr(nf,name).values()]+[0])
    print(name,len(v)-1,'max |val| rad',np.abs(v).max()*math.pi/SCALE)
print('signs',len(nf.sector_sign))
