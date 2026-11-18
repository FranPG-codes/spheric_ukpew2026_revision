"""
exp8_compare.py — Experimento 8: comparación directa de Spheric QSimov
(opciones A y B) con simuladores de propósito general.

Simuladores (cada ejecución en un proceso nuevo, con límite de tiempo y de
memoria; el tiempo es solo el de la simulación, sin arranque ni conversión):

  spheric_B  núcleo Spheric en QSimov, configuración por defecto (SPHERIC_SWAP_H=0)
  spheric_A  núcleo Spheric en QSimov con la opción para H (SPHERIC_SWAP_H=1)
  doki       núcleo original de QSimov (vector de estado), mismo camino QRegistry
  ddsim      MQT DDSIM, CircuitSimulator (diagrama de decisión)
  aer_mps    Qiskit Aer, método matrix_product_state, sin truncamiento

Tamaño de la representación: entradas de la forma normal (Spheric), nodos del
diagrama (DDSIM), número de coeficientes de los tensores (MPS), 2^N (doki).

Familias (mismos generadores y semillas que los experimentos anteriores):
  aleatorio    Clifford aleatorio {H, S, CNOT}, k = 4 y 8, N creciente
  estructurado GHZ en cadena, cluster 1D, cluster 2D, pares de Bell
  clifford_t   7.a (T fijas), hidden shift, sumador de Cuccaro, capas T + H
  generico     control de 1.d (U y RZ en lugar de H y S), k = 4 y 8

Uso:  python exp8_compare.py [familia …]     (sin argumentos: todas)
Escribe $RESULTS_DIR/exp8_compare.csv (por defecto results_v8cmp/).
"""
from __future__ import annotations

import csv
import math
import multiprocessing as mp
import os
import resource
import statistics as st
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results_v8cmp"))
TIMEOUT = float(os.environ.get("CMP_TIMEOUT", "60"))
MEM_GB = float(os.environ.get("CMP_MEM_GB", "5"))
CHECK_N = 12
SIMS = ["spheric_B", "spheric_A", "doki", "ddsim", "aer_mps"]
FIELDS = ["family", "case", "n", "k", "t", "param", "seed", "sim", "status", "time_s", "size",
          "fidelity_vs_doki"]


# ─── Circuitos ───────────────────────────────────────────────────────────────

def cases(families):
    sys.path.insert(0, HERE)
    from common import random_clifford
    from exp1_clifford import ghz_chain, cluster_1d, cluster_2d, bell_pairs
    from exp1d_control import variant
    from exp7_clifford_t import insert_t, hidden_shift, cuccaro_adder
    out = []
    if "aleatorio" in families:
        for k in (4, 8):
            for n in (12, 16, 20, 24, 32, 48, 64, 96, 128):
                for seed in range(3):
                    ops = random_clifford(n, k * n, np.random.default_rng(1000 * n + 10 * k + seed))
                    out.append(dict(family="aleatorio", case=f"k{k}", n=n, k=k, seed=seed, ops=ops))
    if "estructurado" in families:
        for n in (16, 64, 256):
            out.append(dict(family="estructurado", case="ghz_cadena", n=n, seed=0, ops=ghz_chain(n)))
            out.append(dict(family="estructurado", case="cluster_1d", n=n, seed=0, ops=cluster_1d(n)))
            r = int(math.isqrt(n))
            out.append(dict(family="estructurado", case="cluster_2d", n=n, seed=0, ops=cluster_2d(r, r)))
            out.append(dict(family="estructurado", case="pares_bell", n=n, seed=0, ops=bell_pairs(n)))
    if "clifford_t" in families:
        for k in (4, 8):
            for n in (16, 20):
                for t in (0, 4, 16, 64):
                    for seed in range(3):
                        base = random_clifford(n, k * n, np.random.default_rng(1000 * n + 10 * k + seed))
                        ops = insert_t(base, n, t, np.random.default_rng(777 * seed + t))
                        out.append(dict(family="clifford_t", case=f"t_fijo_k{k}", n=n, k=k, t=t,
                                        seed=seed, ops=ops))
        for m in (6, 10, 16):
            for c in (4, 8):
                n, ops, _ = hidden_shift(m, c, np.random.default_rng(31 * m + 7 * c))
                out.append(dict(family="clifford_t", case="hidden_shift", n=n, param=c, seed=0, ops=ops))
        for bits in (4, 6, 8, 12):
            n, ops = cuccaro_adder(bits)
            out.append(dict(family="clifford_t", case="sumador", n=n, param=bits, seed=0, ops=ops))
        for kk in (2, 8, 16):
            rng = np.random.default_rng(31 * kk + 64)
            qs = [int(q) for q in rng.choice(64, kk, replace=False)]
            ops = cluster_2d(8, 8) + [("T", q) for q in qs] + [("H", q) for q in qs]
            out.append(dict(family="clifford_t", case="capas_cluster2d", n=64, k=kk, seed=0, ops=ops))
    if "generico" in families:
        for k in (4, 8):
            for n in (8, 12, 16, 20, 24):
                for seed in range(3):
                    base = random_clifford(n, k * n, np.random.default_rng(1000 * n + 10 * k + seed))
                    ops = variant(base, "generico", 1.0, np.random.default_rng(99991 * seed + 37 * n + k))
                    out.append(dict(family="generico", case=f"k{k}", n=n, k=k, seed=seed, ops=ops))
    return out


def to_qiskit(n, ops):
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(n)
    for o in ops:
        g = o[0]
        if g == "H": qc.h(o[1])
        elif g == "S": qc.s(o[1])
        elif g == "X": qc.x(o[1])
        elif g == "T": qc.t(o[1])
        elif g == "TDG": qc.tdg(o[1])
        elif g == "RZ": qc.rz(o[2], o[1])
        elif g == "U": qc.u(o[2], o[3], o[4], o[1])
        elif g == "CX": qc.cx(o[1], o[2])
        elif g == "CZ": qc.cz(o[1], o[2])
        else: raise ValueError(o)
    return qc


# ─── Trabajadores (un proceso por ejecución) ─────────────────────────────────

def _worker(sim, n, ops, want_state, q):
    try:
        lim = int(MEM_GB * 2 ** 30)
        resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
        if sim.startswith("spheric"):
            os.environ["SPHERIC_SWAP_H"] = "1" if sim == "spheric_A" else "0"
        sys.path.insert(0, HERE)
        state = None
        if sim in ("spheric_A", "spheric_B", "doki"):
            import qsimov as qj
            from common import apply_ops
            if sim == "doki":
                import doki as core
            else:
                from spheres import qsimov_core as core
            # calentamiento: el primer uso de cada puerta en QSimov incluye su análisis
            w = qj.QRegistry(2, doki=core)
            apply_ops(w, [("H", 0), ("S", 0), ("T", 0), ("TDG", 0), ("X", 1), ("CX", 0, 1),
                          ("CZ", 0, 1), ("RZ", 1, 0.3), ("U", 0, 0.1, 0.2, 0.3)])
            r = qj.QRegistry(n, doki=core)
            t0 = time.perf_counter()
            r, _ = apply_ops(r, ops)
            t = time.perf_counter() - t0
            if sim == "doki":
                size = 2 ** n
            else:
                nf = r.reg.nf
                size = len(nf.ent_amp) + len(nf.ent_phase) + len(nf.sector_sign)
            if want_state:
                state = np.asarray(r.get_state())
        elif sim == "ddsim":
            from mqt.core import load
            from mqt.ddsim import CircuitSimulator
            qc = to_qiskit(n, ops)
            qcomp = load(qc)
            s = CircuitSimulator(qcomp)
            t0 = time.perf_counter()
            s.simulate(1)
            t = time.perf_counter() - t0
            size = s.get_active_vector_node_count()
            if want_state:
                state = np.asarray(s.get_constructed_dd().get_vector())
        elif sim == "aer_mps":
            from qiskit_aer import AerSimulator
            qc = to_qiskit(n, ops)
            qc.save_matrix_product_state(label="mps")
            if want_state:
                qc.save_statevector(label="sv")
            backend = AerSimulator(method="matrix_product_state")
            backend.run(to_qiskit(2, [("H", 0), ("CX", 0, 1)]), shots=1).result()   # calentamiento
            t0 = time.perf_counter()
            res = backend.run(qc, shots=1).result()
            t = time.perf_counter() - t0
            data = res.data(0)
            gam, lam = data["mps"]
            size = sum(int(np.asarray(a).size) + int(np.asarray(b).size) for a, b in gam) \
                + sum(int(np.asarray(x).size) for x in lam)
            if want_state:
                state = np.asarray(data["sv"])
        else:
            raise ValueError(sim)
        q.put(("ok", t, size, state))
    except MemoryError as e:
        q.put(("inviable", None, None, str(e)[:80]))
    except Exception as e:                        # noqa: BLE001
        q.put(("error", None, None, f"{type(e).__name__}: {str(e)[:80]}"))


def run_one(sim, n, ops, want_state):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(sim, n, ops, want_state, q))
    p.start()
    try:
        res = q.get(timeout=TIMEOUT + 30)
    except Exception:                             # noqa: BLE001
        res = ("timeout", None, None, None)
    p.join(5)
    if p.is_alive():
        p.kill()
        p.join()
    if res[0] == "ok" and res[1] > TIMEOUT:
        res = ("timeout", res[1], res[2], res[3])
    if res[0] not in ("ok", "timeout") and p.exitcode not in (0, None) and res[0] == "error":
        pass
    return res


def fidelity(a, b):
    if a is None or b is None or len(a) != len(b):
        return ""
    return float(abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real))


def main(families):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "exp8_compare.csv")
    f = open(path, "w", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    cs = cases(families)
    # Una serie = (familia, caso, k, t, param); se para por simulador cuando la
    # mediana de un tamaño falla o supera TIMEOUT.
    dead = set()
    groups = {}
    for c in cs:
        groups.setdefault((c["family"], c["case"], c.get("k"), c.get("t"), c.get("param"), c["n"]), []).append(c)
    t0 = time.time()
    for key in groups:                             # orden de inserción: N creciente
        fam, case, k, t, param, n = key
        series = (fam, case, k, t, param)
        for sim in SIMS:
            if (series, sim) in dead:
                for c in groups[key]:
                    w.writerow(dict(family=fam, case=case, n=n, k=k, t=t, param=param, seed=c["seed"],
                                    sim=sim, status="omitido"))
                continue
            times = []
            for c in groups[key]:
                want = n <= CHECK_N
                status, tm, size, state = run_one(sim, n, c["ops"], want)
                c.setdefault("_states", {})[sim] = state if status == "ok" else None
                times.append(tm if status == "ok" else float("inf"))
                w.writerow(dict(family=fam, case=case, n=n, k=k, t=t, param=param, seed=c["seed"],
                                sim=sim, status=status if status != "ok" else "ok",
                                time_s=tm if tm is not None else "", size=size if size is not None else "",
                                fidelity_vs_doki=""))
                f.flush()
            if st.median(times) > TIMEOUT or st.median(times) == float("inf"):
                dead.add((series, sim))
        # fidelidades frente a doki (N ≤ CHECK_N)
        if n <= CHECK_N:
            for c in groups[key]:
                ref = c["_states"].get("doki")
                for sim in SIMS:
                    if sim != "doki":
                        fid = fidelity(ref, c["_states"].get(sim))
                        if fid != "":
                            w.writerow(dict(family=fam, case=case, n=n, k=k, t=t, param=param,
                                            seed=c["seed"], sim=sim, status="fidelidad",
                                            fidelity_vs_doki=fid))
            f.flush()
        print(f"8 {fam}/{case} n={n} k={k} t={t} p={param} hecho ({time.time() - t0:.0f} s)", flush=True)
    f.close()


if __name__ == "__main__":
    fams = sys.argv[1:] or ["estructurado", "aleatorio", "clifford_t", "generico"]
    main(fams)
    print("terminado", flush=True)
