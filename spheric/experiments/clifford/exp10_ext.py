"""
exp10_ext.py — El experimento 10 (N qubits aleatorios + grupos de 20 CNOT,
10 hacia delante y 10 hacia atrás) con MQT DDSIM y Qiskit Aer MPS.

Mismo estado inicial y misma secuencia de pares que exp10_cnot500.py (misma
semilla y mismo orden de sorteos).  El qubit k empieza en
U(2θ_k, φ_k, 0)|0⟩ = cos θ_k|0⟩ + e^{iφ_k} sin θ_k|1⟩.
Ni DDSIM ni Aer permiten seguir simulando un estado tras añadir puertas, así
que para cada número de grupos g se simula el circuito completo hasta g (en un
proceso nuevo, con límite de tiempo y memoria); el tiempo de un grupo es la
diferencia entre g y g − 1.

Uso:  N_QUBITS=500 python exp10_ext.py ddsim|aer_mps [semilla]
"""
import csv
import math
import multiprocessing as mp
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N = int(os.environ.get("N_QUBITS", "500"))
MAX_GROUPS = int(os.environ.get("MAX_GROUPS", "200"))
LIMIT = float(os.environ.get("RUN_LIMIT", "120"))      # s por simulación completa
MEM_GB = float(os.environ.get("CMP_MEM_GB", "5"))
OUT = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results_v10"))
QUBIT_ORDER = os.environ.get("SPHERIC_QUBIT_ORDER", "lsb")


def _q(k, n):                       # posición en la forma normal (como qsimov_core._q)
    return k + 1 if QUBIT_ORDER == "lsb" else n - k


def sequence(seed=0):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.05, math.pi / 2 - 0.05, N)
    phi = rng.uniform(-math.pi, math.pi, N)
    groups = []
    for _ in range(MAX_GROUPS):
        gates = []
        for g in range(20):
            a, b = (int(x) for x in rng.choice(N, 2, replace=False))
            first, last = sorted((a, b), key=lambda k: _q(k, N))
            gates.append((first, last) if g % 2 == 0 else (last, first))
        groups.append(gates)
    return theta, phi, groups


def circuit(theta, phi, groups, g):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(N)
    for k in range(N):
        qc.u(2 * theta[k], phi[k], 0.0, k)
    for gates in groups[:g]:
        for c, t in gates:
            qc.cx(c, t)
    return qc


def _worker(sim, g, seed, q):
    try:
        lim = int(MEM_GB * 2 ** 30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        theta, phi, groups = sequence(seed)
        qc = circuit(theta, phi, groups, g)
        if sim == "ddsim":
            from mqt.core import load
            from mqt.ddsim import CircuitSimulator
            s = CircuitSimulator(load(qc))
            t0 = time.perf_counter()
            s.simulate(1)
            t = time.perf_counter() - t0
            size = s.get_active_vector_node_count()
            extra = ""
        else:
            from qiskit_aer import AerSimulator
            qc.save_matrix_product_state(label="mps")
            be = AerSimulator(method="matrix_product_state")
            t0 = time.perf_counter()
            res = be.run(qc, shots=1).result()
            t = time.perf_counter() - t0
            gam, lam = res.data(0)["mps"]
            size = sum(int(np.asarray(a).size) + int(np.asarray(b).size) for a, b in gam) \
                + sum(int(np.asarray(x).size) for x in lam)
            extra = max((len(x) for x in lam), default=1)          # dimensión de enlace máxima
        q.put(("ok", t, size, extra))
    except MemoryError as e:
        q.put(("memoria", None, None, str(e)[:60]))
    except Exception as e:                                         # noqa: BLE001
        q.put(("error", None, None, f"{type(e).__name__}: {str(e)[:80]}"))


def run(sim, g, seed):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(sim, g, seed, q))
    p.start()
    try:
        res = q.get(timeout=LIMIT + 60)
    except Exception:                                              # noqa: BLE001
        res = ("limite", None, None, "")
    p.join(5)
    if p.is_alive():
        p.kill()
        p.join()
    if res[0] == "ok" and res[1] > LIMIT:
        res = ("limite",) + tuple(res[1:])
    if res[0] == "error" and p.exitcode and p.exitcode < 0:
        res = ("memoria", None, None, f"proceso terminado (señal {-p.exitcode})")
    return res


def main(sim, seed=0):
    os.makedirs(OUT, exist_ok=True)
    f = open(os.path.join(OUT, f"exp10_{sim}_N{N}.csv"), "w", newline="")
    w = csv.DictWriter(f, fieldnames=["sim", "N", "group", "cnots", "status", "time_total_s",
                                      "time_group_s", "size", "bond_max", "note"])
    w.writeheader()
    prev = 0.0
    print(f"{sim}: N = {N}", flush=True)
    for g in range(0, MAX_GROUPS + 1):
        st, t, size, extra = run(sim, g, seed)
        tg = (t - prev) if (st == "ok" and g > 0) else ""
        w.writerow(dict(sim=sim, N=N, group=g, cnots=20 * g, status=st, time_total_s=t if t else "",
                        time_group_s=tg, size=size if size is not None else "",
                        bond_max=extra if (sim == "aer_mps" and st == "ok") else "",
                        note="" if st == "ok" else extra))
        f.flush()
        print(f"{sim} N={N} grupo {g:3d} ({20 * g} CNOT): {st} "
              f"{'' if t is None else f't={t:.3f} s'} {'' if tg == '' else f'(grupo {tg:.3f} s)'} "
              f"tamaño {size} {'' if sim != 'aer_mps' or st != 'ok' else f'enlace máx {extra}'} "
              f"{'' if st == 'ok' else extra}", flush=True)
        if st != "ok":
            break
        prev = t
    f.close()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
