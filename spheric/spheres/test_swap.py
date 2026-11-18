"""
test_swap.py — Intercambio de qubits contiguos en la forma normal (spheres._swap).

Para formas normales de estados aleatorios (Haar y Clifford), intercambia las
posiciones i, i+1 y comprueba que el vector de estado es el mismo con los dos
bits intercambiados, incluida la fase global.  También comprueba que ir y
volver (dos intercambios) devuelve el mismo estado.

Ejecutar:  python -m spheres.test_swap
"""
import sys
import numpy as np

from spheres._engine import _build_state_data
from spheres import _swap
from spheres.qsimov_core import _extract_with_phase


def haar_state(n, rng):
    v = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    return v / np.linalg.norm(v)


def clifford_state(n, rng):
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    S = np.diag([1, 1j])
    v = np.zeros(1 << n, complex); v[0] = 1
    v = v.reshape([2] * n)
    for _ in range(4 * n):
        r = rng.random()
        q = int(rng.integers(n))
        if r < 0.35:
            v = np.moveaxis(np.tensordot(H, v, axes=([1], [q])), 0, q)
        elif r < 0.6:
            v = np.moveaxis(np.tensordot(S, v, axes=([1], [q])), 0, q)
        elif n > 1:
            c, t = (int(x) for x in rng.choice(n, 2, replace=False))
            idx = [slice(None)] * n; idx[c] = 1
            sub = v[tuple(idx)]
            tt = t if t < c else t - 1
            v[tuple(idx)] = np.flip(sub, axis=tt)
    return v.reshape(-1)


def swapped(v, n, i):
    """v con los qubits de las posiciones i, i+1 (1-based, qubit 1 = MSB) intercambiados."""
    t = v.reshape([2] * n)
    return np.swapaxes(t, i - 1, i).reshape(-1)


def main(trials=300, seed=5):
    rng = np.random.default_rng(seed)
    bad = 0
    worst = 0.0
    for k in range(trials):
        n = int(rng.integers(2, 8))
        v = haar_state(n, rng) if k % 2 else clifford_state(n, rng)
        nf, g0 = _extract_with_phase(v)
        ref = np.exp(1j * g0) * np.asarray(_build_state_data(nf))
        i = int(rng.integers(1, n))
        d = nf.copy()
        g = _swap.swap_adjacent(d, i)
        out = np.exp(1j * (g0 + g)) * np.asarray(_build_state_data(d))
        err = float(np.max(np.abs(out - swapped(ref, n, i))))
        g += _swap.swap_adjacent(d, i)
        back = np.exp(1j * (g0 + g)) * np.asarray(_build_state_data(d))
        err = max(err, float(np.max(np.abs(back - ref))))
        worst = max(worst, err)
        bad += err > 1e-6
    print(f"intercambio contiguo: {trials - bad}/{trials} OK (error máx {worst:.1e})  {_swap.STATS}")
    return bad == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
