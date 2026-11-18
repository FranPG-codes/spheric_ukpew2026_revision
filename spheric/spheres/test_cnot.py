"""
test_cnot.py — CNOT en ambos sentidos (control < target y control > target).

1. Tabla de verdad completa en la base computacional, N = 2..4, todos los
   pares (control, target).  Debe ser exacta, sin signos ni fases.
2. Estados de entrada aleatorios entrelazados y con fases: comparación con
   la matriz CNOT aplicada al statevector, salvo fase global.
3. Identidades:  CNOT(c,t)² = I   y
                 CNOT(t,c) = (H⊗H) · CNOT(c,t) · (H⊗H).

Ejecutar:  python -m spheres.test_cnot
"""

import sys
from itertools import permutations
import numpy as np

from spheres import Circuit, NormalForm
from spheres import gates as g


def basis_state(N, x):
    """|x⟩ preparado con puertas X (x entero, q1 = bit más significativo)."""
    c = Circuit(N)
    for q in range(1, N + 1):
        if (x >> (N - q)) & 1:
            c.add(g.X(q))
    return c.run()


def cnot_ref(v, N, c, t):
    out = v.copy()
    for x in range(1 << N):
        if (x >> (N - c)) & 1:
            out[x ^ (1 << (N - t))] = v[x]
    return out


def same_up_to_phase(a, b, tol=1e-6):
    k = np.argmax(np.abs(b))
    ph = a[k] / b[k]
    return abs(abs(ph) - 1) < tol and np.allclose(a, ph * b, atol=tol)


def test_truth_table():
    ok = tot = 0
    for N in (2, 3, 4):
        for c, t in permutations(range(1, N + 1), 2):
            for x in range(1 << N):
                y = x ^ (1 << (N - t)) if (x >> (N - c)) & 1 else x
                v = basis_state(N, x).apply_cnot(c, t).to_statevector()
                e = np.zeros(1 << N); e[y] = 1
                tot += 1
                ok += np.allclose(v, e, atol=1e-9)   # exacto: sin fase global
    print(f"tabla de verdad (N=2..4, ambos sentidos): {ok}/{tot} OK")
    return ok == tot


def random_state(N, rng):
    psi = NormalForm.zero(N)
    for _ in range(3 * N):
        t = int(rng.integers(1, N + 1))
        a = rng.uniform(0, 2 * np.pi)
        others = [q for q in range(1, N + 1) if q != t]
        if rng.random() < 0.3:
            psi = psi.apply_rz(t, a)
        elif rng.random() < 0.5 and others:
            psi = psi.apply_ry(t, a, {int(rng.choice(others)): 1})
        else:
            psi = psi.apply_ry(t, a)
    return psi


def test_random_states():
    rng = np.random.default_rng(11)
    ok = tot = 0
    fwd = bwd = 0
    for _ in range(300):
        N = int(rng.integers(2, 6))
        c, t = (int(q) for q in rng.choice(np.arange(1, N + 1), 2, replace=False))
        psi = random_state(N, rng)
        ref = cnot_ref(psi.to_statevector(), N, c, t)
        res = psi.apply_cnot(c, t).to_statevector()
        tot += 1
        good = same_up_to_phase(res, ref)
        ok += good
        if c < t: fwd += 1
        else: bwd += 1
        if not good:
            print(f"  FALLO N={N} CNOT({c},{t})")
    print(f"estados aleatorios: {ok}/{tot} OK  ({fwd} c<t, {bwd} c>t)")
    return ok == tot


def test_identities():
    rng = np.random.default_rng(3)
    ok = True
    for _ in range(100):
        N = int(rng.integers(2, 5))
        c, t = (int(q) for q in rng.choice(np.arange(1, N + 1), 2, replace=False))
        psi = random_state(N, rng)
        v = psi.to_statevector()
        # CNOT² = I
        ok &= same_up_to_phase(psi.apply_cnot(c, t).apply_cnot(c, t).to_statevector(), v)
        # CNOT(t,c) = (H⊗H)·CNOT(c,t)·(H⊗H)
        hh = Circuit(N); hh.add_many(g.H(c), g.H(t))
        lhs = psi.apply_cnot(t, c).to_statevector()
        rhs = hh.run(initial=hh.run(initial=psi).apply_cnot(c, t)).to_statevector()
        ok &= same_up_to_phase(lhs, rhs)
    print(f"identidades CNOT² = I y CNOT invertida con H: {'OK' if ok else 'FALLO'}")
    return ok


if __name__ == "__main__":
    r = [test_truth_table(), test_random_states(), test_identities()]
    print("\nTODOS OK" if all(r) else "\nHAY FALLOS")
    sys.exit(0 if all(r) else 1)
