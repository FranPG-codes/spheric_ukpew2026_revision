"""Sonda Aer MPS: circuito del experimento 10 hasta g grupos. Uso: N_QUBITS=N python exp10_sonda_aer.py g1 g2 ..."""
import sys, time, numpy as np
sys.path.insert(0,'/home/claude/spheric/experiments/clifford')
import exp10_ext as e
from qiskit_aer import AerSimulator
th,ph,gr=e.sequence(0)
be=AerSimulator(method="matrix_product_state")
for g in [int(x) for x in sys.argv[1:]]:
    qc=e.circuit(th,ph,gr,g); qc.save_matrix_product_state(label="mps")
    t=time.time(); r=be.run(qc,shots=1).result(); dt=time.time()-t
    gam,lam=r.data(0)["mps"]
    print("aer g",g,"t",round(dt,2),"enlace máx",max((len(x) for x in lam),default=1),flush=True)
