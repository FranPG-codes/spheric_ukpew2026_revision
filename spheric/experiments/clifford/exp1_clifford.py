"""
exp1_clifford.py — Experimento 1: Spheric QSimov en circuitos Clifford.

Uso:  python exp1_clifford.py {random|structured|measure|all} [--quick]

Escribe un CSV por sub-experimento en results/:
  1a  exp1a_random.csv       circuitos aleatorios {H, S, CNOT}
  1b  exp1b_structured.csv   GHZ, estados cluster 1D/2D, pares de Bell
  1c  exp1c_measure.csv      Clifford con medidas intermedias (QSystem)
"""

from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import random_clifford, run, check_against_doki   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results"))
QUICK = "--quick" in sys.argv


def writer(name, fields):
    path = os.path.join(OUT, name)
    f = open(path, "w", newline="")
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    return f, w


METRICS = ["time_s", "gates", "path_diagonal", "path_x", "path_block", "built_block_max", "max_block", "mean_block", "entries", "ent_amp",
           "ent_phase", "sector_sign", "max_entries", "largest_comp", "quantized_frac"]


# ─── 1a. Aleatorios {H, S, CNOT} ─────────────────────────────────────────────

def exp_random():
    ns = [4, 6, 8, 10, 12, 14, 16] if not QUICK else [4, 8]
    ks = [1, 2, 4, 8] if not QUICK else [1, 4]
    seeds = range(10 if not QUICK else 2)
    f, w = writer("exp1a_random.csv",
                  ["n", "k", "seed", "n_cnot"] + METRICS + ["err_doki"])
    for n in ns:
        for k in ks:
            for seed in seeds:
                rng = np.random.default_rng(1000 * n + 10 * k + seed)
                ops = random_clifford(n, k * n, rng)
                r = run(n, ops, seed=seed)
                r.update(n=n, k=k, seed=seed,
                         n_cnot=sum(1 for o in ops if o[0] == "CX"))
                r["err_doki"] = (check_against_doki(n, ops, r["struct"])
                                 if n <= 12 else "")
                w.writerow(r)
                f.flush()
            print(f"1a n={n} k={k} hecho", flush=True)
    f.close()


# ─── 1b. Estructurados ───────────────────────────────────────────────────────

def ghz_chain(n):
    return [("H", 0)] + [("CX", i, i + 1) for i in range(n - 1)]


def ghz_star(n):
    return [("H", 0)] + [("CX", 0, i) for i in range(1, n)]


def cluster_1d(n, perm=None):
    p = list(range(n)) if perm is None else list(perm)
    return [("H", p[i]) for i in range(n)] + [("CZ", p[i], p[i + 1]) for i in range(n - 1)]


def cluster_2d(r, c):
    idx = lambda i, j: i * c + j                     # orden por filas
    ops = [("H", q) for q in range(r * c)]
    for i in range(r):
        for j in range(c):
            if j + 1 < c:
                ops.append(("CZ", idx(i, j), idx(i, j + 1)))
            if i + 1 < r:
                ops.append(("CZ", idx(i, j), idx(i + 1, j)))
    return ops


def bell_pairs(n):
    ops = []
    for i in range(0, n - 1, 2):
        ops += [("H", i), ("CX", i, i + 1)]
    return ops


def exp_structured():
    ns = [4, 8, 12, 16, 20] if not QUICK else [4, 8]
    grids = [(2, 2), (2, 4), (3, 3), (3, 4), (4, 4), (4, 5)] if not QUICK else [(2, 2), (3, 3)]
    reps = 3 if not QUICK else 1
    f, w = writer("exp1b_structured.csv", ["family", "n", "shape", "rep"] + METRICS + ["err_doki"])

    def do(family, n, ops, shape=""):
        for rep in range(reps):
            r = run(n, ops, seed=rep)
            r.update(family=family, n=n, shape=shape, rep=rep)
            r["err_doki"] = check_against_doki(n, ops, r["struct"]) if (n <= 12 and rep == 0) else ""
            w.writerow(r)
            f.flush()
        print(f"1b {family} n={n} {shape} hecho", flush=True)

    for n in ns:
        do("ghz_cadena", n, ghz_chain(n))
        do("ghz_estrella", n, ghz_star(n))
        do("cluster_1d", n, cluster_1d(n))
        perm = np.random.default_rng(n).permutation(n)
        do("cluster_1d_permutado", n, cluster_1d(n, perm))
        do("pares_bell", n, bell_pairs(n))
    for r_, c_ in grids:
        do("cluster_2d", r_ * c_, cluster_2d(r_, c_), f"{r_}x{c_}")
    f.close()


# ─── 1c. Con medidas intermedias ─────────────────────────────────────────────
#
# Se usa QRegistry: al medir, el qubit sale del estado cuántico (pasa a bit
# clásico), igual que en doki.  Para mantener N qubits activos, cada qubit
# medido se sustituye por uno nuevo en |0⟩ tomado de una reserva.  Los qubits
# de reserva están en un estado producto |0⟩ y no cuestan nada en la forma
# normal (no tienen entradas ni comparten bloque).
# (No se usa QSystem: en QSimov original, reutilizar un qubit medido y volver
#  a entrelazarlo produce KeyError, también con doki; ver bitácora.)

def random_with_measure(n, n_gates, p_meas, rng):
    """Clifford aleatorio sobre n qubits activos; con prob. p_meas tras cada
    puerta se mide un qubit activo, que se reemplaza por uno nuevo en |0⟩."""
    active = list(range(n))
    nxt = n
    ops = []
    for g in random_clifford(n, n_gates, rng):
        ops.append((g[0],) + tuple(active[i] for i in g[1:]))
        if rng.random() < p_meas:
            j = int(rng.integers(n))
            ops.append(("M", active[j]))
            active[j] = nxt
            nxt += 1
    return nxt, ops


def repetition_code(d, rounds, measure=True):
    """
    Código de repetición de distancia d.  Datos 0..d-1 en (|0…0⟩+|1…1⟩)/√2;
    cada ronda usa d−1 ancillas nuevas que miden las paridades Z_j Z_{j+1}.
    measure=False: mismas puertas sin medir las ancillas.
    """
    ops = [("H", 0)] + [("CX", 0, i) for i in range(1, d)]
    nxt = d
    for _ in range(rounds):
        for j in range(d - 1):
            a = nxt
            nxt += 1
            ops += [("CX", j, a), ("CX", j + 1, a)]
            if measure:
                ops.append(("M", a))
    return nxt, ops


def exp_measure():
    f, w = writer("exp1c_measure.csv",
                  ["family", "n", "n_total", "p_meas", "d", "rounds", "measured",
                   "seed", "n_meas"] + METRICS)
    ns = [8, 12, 16] if not QUICK else [6]
    ps = [0.0, 0.05, 0.1, 0.2, 0.4] if not QUICK else [0.0, 0.2]
    seeds = range(10 if not QUICK else 2)
    for n in ns:
        for p in ps:
            for seed in seeds:
                rng = np.random.default_rng(7000 * n + int(100 * p) + seed)
                n_total, ops = random_with_measure(n, 4 * n, p, rng)
                r = run(n_total, ops, structure="registry", seed=seed)
                r.update(family="aleatorio_con_medida", n=n, n_total=n_total,
                         p_meas=p, seed=seed,
                         n_meas=sum(1 for o in ops if o[0] == "M"))
                w.writerow(r)
                f.flush()
            print(f"1c aleatorio n={n} p={p} hecho", flush=True)
    ds = [3, 5, 7, 9] if not QUICK else [3]
    rounds_list = [1, 2, 4, 6, 8, 10] if not QUICK else [1, 2]
    for d in ds:
        for rounds in rounds_list:
            for measured in (True, False):
                n_total, ops = repetition_code(d, rounds, measured)
                if not measured and n_total > 17:
                    continue                    # sin medir el bloque es todo el registro
                r = run(n_total, ops, structure="registry", seed=0)
                r.update(family="codigo_repeticion", n=d, n_total=n_total, d=d,
                         rounds=rounds, measured=measured, seed=0,
                         n_meas=sum(1 for o in ops if o[0] == "M"))
                w.writerow(r)
                f.flush()
            print(f"1c repetición d={d} rondas={rounds} hecho", flush=True)
    f.close()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(OUT, exist_ok=True)
    t = time.time()
    if what in ("random", "all"):
        exp_random()
    if what in ("structured", "all"):
        exp_structured()
    if what in ("measure", "all"):
        exp_measure()
    print(f"terminado en {time.time() - t:.1f} s", flush=True)
