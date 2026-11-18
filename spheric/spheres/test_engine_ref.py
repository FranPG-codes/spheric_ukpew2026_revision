"""
test_engine_ref.py — Motor de puertas frente a una simulación matricial directa.

Circuitos aleatorios con Ry, Rz, Ry/Rz controladas, H, X, CNOT y CZ
(N = 1..6).  Compara el statevector de la NF con el de referencia salvo
fase global.

Ejecutar:  python -m spheres.test_engine_ref
"""

import sys
import numpy as np

from spheres import Circuit, NormalForm
from spheres import gates as g

H_M = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
X_M = np.array([[0, 1], [1, 0]])


def ref_apply(v, N, t, U, ctrls):
    out = v.copy()
    for x in range(1 << N):
        if (x >> (N - t)) & 1:
            continue
        if any(((x >> (N - c)) & 1) != cv for c, cv in ctrls.items()):
            continue
        x1 = x | (1 << (N - t))
        out[x] = U[0, 0] * v[x] + U[0, 1] * v[x1]
        out[x1] = U[1, 0] * v[x] + U[1, 1] * v[x1]
    return out


def same(a, b, tol=1e-6):
    k = np.argmax(np.abs(b))
    ph = a[k] / b[k]
    return abs(abs(ph) - 1) < tol and np.allclose(a, ph * b, atol=tol)


def random_gate(N, rng):
    """Devuelve (puerta del simulador, qubit, matriz 2×2, controles de referencia)."""
    t = int(rng.integers(1, N + 1))
    others = [q for q in range(1, N + 1) if q != t]
    a = rng.uniform(0, 2 * np.pi)
    r = rng.random()
    if r < 0.12:
        return g.H(t), t, H_M, {}
    if r < 0.20:
        return g.X(t), t, X_M, {}
    lower = [q for q in others if q < t]
    if r < 0.32 and others:
        c = int(rng.choice(others))         # control antes o después del target
        return g.CNOT(c, t), t, X_M, {c: 1}
    if r < 0.42 and others:
        c = int(rng.choice(others))
        return g.CZ(c, t), t, np.diag([1, -1]), {c: 1}
    if r < 0.62:
        if lower and rng.random() < 0.5:
            c = int(rng.choice(lower))      # CRz: Rz estándar diag(e^{-iφ/2}, e^{iφ/2})
            return (g.CRz(c, t, a), t,
                    np.diag([np.exp(-0.5j * a), np.exp(0.5j * a)]), {c: 1})
        return g.Rz(t, a), t, np.diag([1, np.exp(1j * a)]), {}
    cs, sn = np.cos(a / 2), np.sin(a / 2)
    U = np.array([[cs, -sn], [sn, cs]])
    if others and rng.random() < 0.5:
        c = int(rng.choice(others))
        cv = int(rng.random() < 0.7)
        gate = g.CRy(c, t, a) if cv else g.C0Ry(c, t, a)
        return gate, t, U, {c: cv}
    return g.Ry(t, a), t, U, {}


def main(trials=600, seed=5):
    rng = np.random.default_rng(seed)
    bad = 0
    for _ in range(trials):
        N = int(rng.integers(1, 7))
        c = Circuit(N)
        v = np.zeros(1 << N, complex); v[0] = 1
        for _ in range(int(rng.integers(1, 3 * N + 3))):
            gate, t, U, ctrls = random_gate(N, rng)
            c.add(gate)
            v = ref_apply(v, N, t, U, ctrls)
        if not same(c.run().to_statevector(), v):
            bad += 1
    print(f"motor vs referencia matricial: {trials - bad}/{trials} OK")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
