import json, sys, time, math, os, resource
import numpy as np
import rp

def qiskit_circ(N, theta, phi, gates):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(N)
    for k in range(N): qc.u(2*theta[k], phi[k], 0, k)
    for g in gates:
        if g[0] == "C":
            {"CX": qc.cx, "CZ": qc.cz, "CH": qc.ch}[g[1]](g[2], g[3])
        else:
            qc.u(*g[1], g[2])
    return qc

def main(sim, N, alpha, topology, seed):
    theta, phi, gates, pairs = rp.make_circuit(N, alpha, "CX", seed, True, topology)
    if sim == "spheric":
        d = rp.run(N, alpha, "CX", seed, True, topology, tlimit=120)
        return dict(time_s=d["time_s"], status=d["status"], size=d["entries"])
    qc = qiskit_circ(N, theta, phi, gates)
    if sim == "aer_mps":
        from qiskit_aer import AerSimulator
        be = AerSimulator(method="matrix_product_state")
        qc.save_matrix_product_state(label="mps")
        t = time.perf_counter(); r = be.run(qc, shots=1).result(); dt = time.perf_counter() - t
        gam, lam = r.data(0)["mps"]
        return dict(time_s=dt, status="ok", size=max((len(x) for x in lam), default=1))
    if sim == "ddsim":
        from mqt.core import load
        from mqt.ddsim import CircuitSimulator
        s = CircuitSimulator(load(qc)); t = time.perf_counter(); s.simulate(1); dt = time.perf_counter() - t
        return dict(time_s=dt, status="ok", size=s.get_active_vector_node_count())
    if sim == "fid":       # Spheric statevector vs Aer statevector (small N)
        from qiskit.quantum_info import Statevector
        th, ph, g, _ = theta, phi, gates, pairs
        reg = rp.init_registry(N, th, ph)
        for x in g: reg = rp.apply(reg, x)
        a = np.asarray(reg.statevector()); b = Statevector(qc).data
        return dict(status="ok", fidelity=float(abs(np.vdot(a, b))**2))

if __name__ == "__main__":
    kw = json.loads(sys.argv[1])
    resource.setrlimit(resource.RLIMIT_AS, (5 * 2**30, 5 * 2**30))
    d = main(**kw); d.update(kw); print(json.dumps(d))
