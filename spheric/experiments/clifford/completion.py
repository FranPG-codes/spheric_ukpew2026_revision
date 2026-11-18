"""
completion.py — ¿Cuántas entradas de la forma normal se deben a sectores imposibles?

Para el qubit i, un sector S (valores de los qubits anteriores) es IMPOSIBLE si
su probabilidad es 0.  Sus parámetros θᵢ(S), φᵢ(S), σᵢ(S) no afectan a ninguna
amplitud, pero el extractor actual les da el valor 0 y, al pasar a la base de
Möbius (diferencias entre sectores), generan entradas espurias que además
enlazan qubits que no están entrelazados.

Este análisis recalcula, SIN cambiar el estado, los parámetros de los sectores
imposibles con una regla de herencia:  valor(S) = valor(S sin uno de sus bits),
y cuenta las entradas y el tamaño de la mayor componente resultantes.

  · actual  : forma normal tal como la deja el núcleo
  · hereda_ultimo  : se quita el bit del qubit más reciente de S
  · hereda_primero : se quita el bit del qubit más antiguo de S

Solo es un análisis (la forma normal del simulador no se modifica).
"""

from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import random_clifford, run                        # noqa: E402
from exp1_clifford import repetition_code, cluster_1d          # noqa: E402
from spheres._codec import SCALE                               # noqa: E402

POS = math.pi / SCALE
TOL = 1e-7


def sector_index(S, i):
    p = 0
    for k in range(i - 1):
        if (i - 1 - k) in S:
            p |= 1 << k
    return p


def accumulated(nf, i):
    """Arrays θᵢ(p), φᵢ(p), σᵢ(p) (paridad) acumulados sobre los 2^(i-1) sectores."""
    n_sec = 1 << (i - 1)
    th = np.zeros(n_sec); ph = np.zeros(n_sec); sg = np.zeros(n_sec, dtype=np.int64)
    th[0] = int(nf.amp[i - 1]) * POS
    ph[0] = int(nf.phase[i - 1]) * POS
    for (S, j), v in nf.ent_amp.items():
        if j == i and S:
            th[sector_index(S, i)] += int(v) * POS
    for (S, j), v in nf.ent_phase.items():
        if j == i and S:
            ph[sector_index(S, i)] += int(v) * POS
    for (S, j) in nf.sector_sign:
        if j == i:
            sg[sector_index(S, i)] ^= 1
    for k in range(i - 1):
        s = 1 << k
        for a in (th, ph):
            t = a.reshape(-1, s << 1); t[:, s:] += t[:, :s]
        t = sg.reshape(-1, s << 1); t[:, s:] ^= t[:, :s]
    return th, ph, sg


def prefix_valid(v, N, i):
    """valid[p] = probabilidad del prefijo p (qubits 1..i-1) > 0."""
    pv = np.abs(v) ** 2
    w = pv.reshape(1 << (i - 1), -1).sum(axis=1)     # el prefijo son los bits altos
    # el índice de prefijo del vector usa q1 como bit más alto; el de la forma
    # normal usa el bit k ↔ qubit i-1-k (q_{i-1} en el bit 0): son el mismo entero
    return w > 1e-20


def complete(arr, valid, mode, xor=False):
    out = arr.copy()
    for p in range(1, len(arr)):
        if not valid[p]:
            if mode == "hereda_ultimo":
                q = p & (p - 1)                        # quita el bit más bajo (qubit más reciente)
            else:
                q = p & ~(1 << (p.bit_length() - 1))   # quita el bit más alto (qubit más antiguo)
            out[p] = out[q]
    return out


def differentials(arr, xor=False):
    a = arr.copy()
    n = len(a).bit_length() - 1
    for k in range(n):
        s = 1 << k
        t = a.reshape(-1, s << 1)
        if xor:
            t[:, s:] ^= t[:, :s]
        else:
            t[:, s:] -= t[:, :s]
    return a


def wrapped_nonzero(d):
    w = np.remainder(d + math.pi, 2 * math.pi) - math.pi
    return np.abs(w) > TOL


def analyse(nf, v, mode):
    N = nf.N
    links = []
    entries = 0
    for i in range(1, N + 1):
        th, ph, sg = accumulated(nf, i)
        if mode != "actual":
            val = prefix_valid(v, N, i)
            th, ph, sg = complete(th, val, mode), complete(ph, val, mode), complete(sg, val, mode)
        dth, dph, dsg = differentials(th), differentials(ph), differentials(sg, xor=True)
        nz = wrapped_nonzero(dth) | False
        nzp = wrapped_nonzero(dph)
        for p in range(1, len(th)):
            for flag in (nz[p], nzp[p], bool(dsg[p])):
                if flag:
                    entries += 1
                    S = [i - 1 - k for k in range(i - 1) if (p >> k) & 1]
                    links.append(S + [i])
        if dsg[0]:
            entries += 1                                  # σ del sector vacío
    parent = list(range(N + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for L in links:
        for a, b in zip(L, L[1:]):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    sizes = {}
    for q in range(1, N + 1):
        sizes[find(q)] = sizes.get(find(q), 0) + 1
    return entries, max(sizes.values())


def main():
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "exp1d_completion.csv")
    f = open(out, "w", newline="")
    w = csv.writer(f)
    w.writerow(["family", "n", "k", "seed", "mode", "entries", "largest_comp"])
    cases = []
    for n in (6, 8, 10, 12):
        for k in (2, 4, 8):
            for seed in range(10):
                rng = np.random.default_rng(1000 * n + 10 * k + seed)   # mismas semillas que 1a
                cases.append(("aleatorio", n, k, seed, n, random_clifford(n, k * n, rng)))
    for d, rounds in ((3, 1), (3, 2), (3, 3), (5, 1)):
        n_total, ops = repetition_code(d, rounds, measure=False)
        cases.append(("repeticion_sin_medir", d, rounds, 0, n_total, ops))
    for n in (8, 12):
        perm = np.random.default_rng(n).permutation(n)
        cases.append(("cluster_1d_permutado", n, 0, 0, n, cluster_1d(n, perm)))
    for fam, n, k, seed, n_total, ops in cases:
        r = run(n_total, ops, measure_stats=False)
        reg = r["struct"].reg
        v = np.asarray(reg.statevector())
        for mode in ("actual", "hereda_ultimo", "hereda_primero"):
            e, lc = analyse(reg.nf, v, mode)
            w.writerow([fam, n, k, seed, mode, e, lc])
        f.flush()
    f.close()
    print("hecho", out)


if __name__ == "__main__":
    main()
