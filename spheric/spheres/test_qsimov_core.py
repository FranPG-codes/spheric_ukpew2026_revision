"""
test_qsimov_core.py — Núcleo Spheric (spheres.qsimov_core) frente a doki.

Ejecuta exactamente las mismas operaciones con doki (núcleo C original de
QSimov) y con el núcleo Spheric, y compara amplitud a amplitud (sin quitar
la fase global: el núcleo Spheric conserva la fase global igual que doki).

  1. Puertas aleatorias de 1, 2 y 3 targets (matrices unitarias de Haar),
     con controles y anticontroles en posiciones arbitrarias.
  2. Medidas con las MISMAS tiradas: mismos resultados y mismo estado
     residual (los qubits medidos se eliminan, como en doki).
  3. registry_join, registry_new_data, registry_prob, registry_get canónico.

Requiere doki (pip install doki-Mowstyl).
Ejecutar:  python -m spheres.test_qsimov_core
"""

import sys
import numpy as np

try:
    import doki
except ImportError:          # pragma: no cover
    print("doki no está instalado: test omitido")
    sys.exit(0)

from spheres import qsimov_core as sdoki


def haar(n, rng):
    d = 1 << n
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def state(mod, reg, n, canonical=False):
    return np.array([mod.registry_get(reg, i, canonical, False) for i in range(1 << n)])


def random_op(n, rng):
    k = int(rng.integers(1, min(3, n) + 1))
    ids = list(rng.permutation(n))
    targets = [int(i) for i in ids[:k]]
    rest = [int(i) for i in ids[k:]]
    controls, anticontrols = set(), set()
    for q in rest:
        r = rng.random()
        if r < 0.25:
            controls.add(q)
        elif r < 0.35:
            anticontrols.add(q)
    return haar(k, rng), targets, controls, anticontrols


def test_gates(trials=300, seed=1):
    rng = np.random.default_rng(seed)
    bad = 0
    worst = 0.0
    for _ in range(trials):
        n = int(rng.integers(1, 7))
        a = doki.registry_new(n, False)
        b = sdoki.registry_new(n, False)
        for _ in range(int(rng.integers(1, 3 * n + 2))):
            U, t, c, ac = random_op(n, rng)
            g = doki.gate_new(len(t), U.tolist(), False)
            a = doki.registry_apply(a, g, t, c, ac, -1, False)
            b = sdoki.registry_apply(b, g, t, c, ac, -1, False)   # objeto doki
        err = np.max(np.abs(state(doki, a, n) - state(sdoki, b, n)))
        worst = max(worst, err)
        bad += err > 1e-6
    print(f"puertas arbitrarias (1-3 targets, controles/anticontroles): "
          f"{trials - bad}/{trials} OK  (error máx {worst:.1e})")
    return bad == 0


def test_measure(trials=300, seed=2):
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(trials):
        n = int(rng.integers(1, 7))
        a = doki.registry_new(n, False)
        b = sdoki.registry_new(n, False)
        for _ in range(2 * n + 1):
            U, t, c, ac = random_op(n, rng)
            a = doki.registry_apply(a, doki.gate_new(len(t), U.tolist(), False), t, c, ac, -1, False)
            b = sdoki.registry_apply(b, U, t, c, ac, -1, False)    # matriz numpy
        mask = int(rng.integers(1, 1 << n))
        nm = bin(mask).count("1")
        rolls = list(rng.random(nm))
        ra, ma = doki.registry_measure(a, mask, rolls[:], -1, False)
        rb, mb = sdoki.registry_measure(b, mask, rolls[:], -1, False)
        ok = list(ma) == list(mb)
        rem = n - nm
        if ok and rem > 0:
            ok = np.allclose(state(doki, ra, rem), state(sdoki, rb, rem), atol=1e-6)
        elif ok:
            ok = ra is None and rb is None
        bad += not ok
    print(f"medida con las mismas tiradas (resultado y estado residual): "
          f"{trials - bad}/{trials} OK")
    return bad == 0


def test_misc(seed=3):
    rng = np.random.default_rng(seed)
    ok = True
    for _ in range(100):
        n1, n2 = int(rng.integers(1, 4)), int(rng.integers(1, 4))
        regs = []
        for n in (n1, n2):
            a = doki.registry_new(n, False)
            b = sdoki.registry_new(n, False)
            for _ in range(2 * n):
                U, t, c, ac = random_op(n, rng)
                a = doki.registry_apply(a, doki.gate_new(len(t), U.tolist(), False), t, c, ac, -1, False)
                b = sdoki.registry_apply(b, U, t, c, ac, -1, False)
            regs.append((a, b))
        ja = doki.registry_join(regs[0][0], regs[1][0], -1, False)
        jb = sdoki.registry_join(regs[0][1], regs[1][1], -1, False)
        n = n1 + n2
        va, vb = state(doki, ja, n), state(sdoki, jb, n)
        ok &= np.allclose(va, vb, atol=1e-6)
        ok &= np.allclose(state(doki, ja, n, True), state(sdoki, jb, n, True), atol=1e-6)
        for q in range(n):
            ok &= abs(doki.registry_prob(ja, q, -1, False)
                      - sdoki.registry_prob(jb, q, -1, False)) < 1e-6
        nb = sdoki.registry_new_data(n, list(va), False)
        ok &= np.allclose(state(sdoki, nb, n), va, atol=1e-6)
    print(f"join, prob, canonical, new_data: {'OK' if ok else 'FALLO'}")
    return ok


if __name__ == "__main__":
    r = [test_gates(), test_measure(), test_misc()]
    print("\nTODOS OK" if all(r) else "\nHAY FALLOS")
    sys.exit(0 if all(r) else 1)
