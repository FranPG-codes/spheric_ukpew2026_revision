"""
test_native.py — Caminos nativos del núcleo (spheres._native) frente a doki.

Circuitos aleatorios dominados por puertas que el núcleo aplica sin bloque
(diagonales y X controladas), mezcladas con puertas generales (H, U) que
crean superposición y entrelazamiento arbitrarios.  Se comparan las
amplitudes con doki SIN quitar la fase global.

  · diagonales: Z, S, T, P(φ), RZ(φ), CZ, CP, CRZ, ZZ(θ) (2 targets),
    con controles y anticontroles en cualquier posición
  · X, Y, CNOT, Toffoli (controles anteriores al target → camino nativo;
    posteriores → bloque), X con anticontrol (bloque)

Ejecutar:  python -m spheres.test_native
"""

import sys
import numpy as np

try:
    import doki
except ImportError:                    # pragma: no cover
    print("doki no está instalado: test omitido")
    sys.exit(0)

from spheres import qsimov_core as sdoki


def haar(n, rng):
    d = 1 << n
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])


def ph(a):
    return np.diag([1, np.exp(1j * a)])


def rz(a):
    return np.diag([np.exp(-0.5j * a), np.exp(0.5j * a)])


def random_op(n, rng):
    ids = [int(i) for i in rng.permutation(n)]
    r = rng.random()
    a = float(rng.uniform(-np.pi, np.pi))
    if r < 0.15:
        return H, ids[:1], set(), set()
    if r < 0.22:
        return haar(1, rng), ids[:1], set(), set()
    if r < 0.45:                                       # diagonales de 1 target
        U = [np.diag([1, -1]), ph(np.pi / 2), ph(np.pi / 4), ph(a), rz(a)][int(rng.integers(5))]
        ctr = set(ids[1:1 + int(rng.integers(0, min(3, n)))]) if n > 1 else set()
        anti = set()
        if n > 2 and rng.random() < 0.3:
            anti = {ids[-1]} - ctr
        return U, ids[:1], ctr, anti
    if r < 0.52 and n > 1:                             # ZZ(θ): diagonal de 2 targets
        U = np.diag([np.exp(-0.5j * a), np.exp(0.5j * a), np.exp(0.5j * a), np.exp(-0.5j * a)])
        return U, ids[:2], set(), set()
    # X / Y controladas
    U = X if rng.random() < 0.8 else Y
    nc = int(rng.integers(0, min(3, n)))
    ctr = set(ids[1:1 + nc])
    anti = set()
    if n > 2 and rng.random() < 0.1:
        anti = {ids[-1]} - ctr
    return U, ids[:1], ctr, anti


def state(mod, reg, n):
    return np.array([mod.registry_get(reg, i, False, False) for i in range(1 << n)])


def main(trials=400, seed=11):
    rng = np.random.default_rng(seed)
    bad = 0
    worst = 0.0
    sdoki.reset_stats()
    for _ in range(trials):
        n = int(rng.integers(1, 8))
        a = doki.registry_new(n, False)
        b = sdoki.registry_new(n, False)
        for _ in range(int(rng.integers(1, 4 * n + 4))):
            U, t, c, ac = random_op(n, rng)
            a = doki.registry_apply(a, doki.gate_new(len(t), U.tolist(), False), t, c, ac, -1, False)
            b = sdoki.registry_apply(b, U, t, c, ac, -1, False)
        err = float(np.max(np.abs(state(doki, a, n) - state(sdoki, b, n))))
        worst = max(worst, err)
        bad += err > 1e-6
    st = dict(sdoki.STATS)
    tot = st["diagonal"] + st["x_controlada"] + st["bloque"]
    print(f"caminos nativos frente a doki: {trials - bad}/{trials} OK (error máx {worst:.1e})")
    print(f"puertas: {tot}  diagonal {st['diagonal']}  x_controlada {st['x_controlada']}  "
          f"bloque {st['bloque']}")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
