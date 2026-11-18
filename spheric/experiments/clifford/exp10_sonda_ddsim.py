"""Sonda DDSIM: N qubits aleatorios + una CNOT (control, target). Uso: python exp10_sonda_ddsim.py N control target"""
import sys, time, numpy as np, math
from qiskit import QuantumCircuit
from mqt.core import load
from mqt.ddsim import CircuitSimulator
N=int(sys.argv[1]); a=int(sys.argv[2]); b=int(sys.argv[3])
rng=np.random.default_rng(0)
th=rng.uniform(0.05,math.pi/2-0.05,N); ph=rng.uniform(-math.pi,math.pi,N)
qc=QuantumCircuit(N)
for q in range(N): qc.u(2*th[q],ph[q],0,q)
qc.cx(a,b)
s=CircuitSimulator(load(qc)); t=time.time(); s.simulate(1); print(N,a,b,round(time.time()-t,3),"nodos",s.get_active_vector_node_count(),flush=True)
