"""
test_collapse.py — Medida con colapso de la función de onda.

Compara NormalForm.measure() con la proyección exacta sobre el statevector:

    |Ψ'⟩ = Π_b |Ψ⟩ / ‖Π_b |Ψ⟩‖

para circuitos aleatorios (Ry/Rz, controladas, con fases), todos los qubits
y ambos resultados (forzados con outcome=).  La comparación es salvo fase
global.  Además comprueba la estadística de Born y medidas encadenadas.

Ejecutar:  python -m spheres.test_collapse
"""

import sys
import numpy as np

from spheres import NormalForm


def random_state(N, n_gates, rng, phases=True):
    psi = NormalForm.zero(N)
    for _ in range(n_gates):
        t = int(rng.integers(1, N + 1))
        others = [q for q in range(1, N + 1) if q != t]
        ctrls = {}
        if others and rng.random() < 0.5:
            c = int(rng.choice(others))
            ctrls = {c: 1}
        if phases and rng.random() < 0.4:
            # Rz controlada: la NF exige control < target
            ctrls = {c: 1 for c in ctrls if c < t}
            psi = psi.apply_rz(t, rng.uniform(0, 2 * np.pi), ctrls)
        else:
            if ctrls and rng.random() < 0.3:
                ctrls = {list(ctrls)[0]: 0}
            psi = psi.apply_ry(t, rng.uniform(0, 2 * np.pi), ctrls)
    return psi


def project(v, N, i, b):
    bit = (np.arange(1 << N) >> (N - i)) & 1
    w = np.where(bit == b, v, 0).astype(complex)
    p = float(np.sum(np.abs(w) ** 2))
    return w / np.sqrt(p) if p > 0 else w, p


def same_up_to_phase(a, b, tol=1e-6):
    a = np.asarray(a, complex); b = np.asarray(b, complex)
    k = np.argmax(np.abs(b))
    if abs(b[k]) < 1e-12:
        return np.allclose(a, 0, atol=tol)
    ph = a[k] / b[k]
    return abs(abs(ph) - 1) < tol and np.allclose(a, ph * b, atol=tol)


def test_exact_projection():
    rng = np.random.default_rng(1234)
    n_ok = n_tot = n_fast = 0
    worst = 0.0
    for trial in range(150):
        N = int(rng.integers(1, 6))
        psi = random_state(N, int(rng.integers(1, 3 * N + 3)), rng,
                           phases=(trial % 3 != 0))
        v = psi.to_statevector()
        for i in range(1, N + 1):
            for b in (0, 1):
                w, p = project(v, N, i, b)
                if p < 1e-10:
                    continue
                theta_dep = any(j == i and S for (S, j) in psi._data.ent_amp)
                n_fast += not theta_dep
                bit, psi2, prob = psi.measure(i, outcome=b)
                v2 = psi2.to_statevector()
                err = abs(prob - p)
                ok = (bit == b and err < 1e-6 and same_up_to_phase(v2, w)
                      and abs(np.linalg.norm(v2) - 1) < 1e-6)
                worst = max(worst, err)
                n_tot += 1
                n_ok += ok
                if not ok:
                    print(f"FALLO N={N} i={i} b={b} p={p:.4f} prob={prob:.4f}")
    print(f"proyección exacta: {n_ok}/{n_tot} OK  "
          f"({n_fast} camino rápido, {n_tot - n_fast} general)")
    return n_ok == n_tot


def test_born_statistics():
    rng = np.random.default_rng(7)
    psi = random_state(4, 12, rng)
    v = psi.to_statevector()
    ok = True
    for i in range(1, 5):
        _, p1 = project(v, 4, i, 1)
        shots = 4000
        ones = sum(psi.measure(i, rng=rng)[0] for _ in range(shots))
        f = ones / shots
        sigma = np.sqrt(p1 * (1 - p1) / shots) + 1e-12
        good = abs(f - p1) < 5 * sigma
        ok &= good
        print(f"Born q{i}: p1={p1:.4f}  frecuencia={f:.4f}  {'OK' if good else 'FALLO'}")
    return ok


def test_repeat_and_chain():
    rng = np.random.default_rng(99)
    ok = True
    for _ in range(50):
        N = 4
        psi = random_state(N, 14, rng)
        order = list(rng.permutation(np.arange(1, N + 1)))
        bits = {}
        cur = psi
        for i in order:
            b, cur, _ = cur.measure(int(i), rng=rng)
            bits[int(i)] = b
            # Repetir la medida sobre el estado colapsado da el mismo resultado
            b2, _, p2 = cur.measure(int(i), rng=rng)
            ok &= (b2 == b and abs(p2 - 1) < 1e-9)
        # Tras medir todos, el estado es el estado base medido
        v = cur.to_statevector()
        idx = sum(bits[q] << (N - q) for q in range(1, N + 1))
        ok &= abs(abs(v[idx]) - 1) < 1e-6
    print(f"medidas repetidas y encadenadas: {'OK' if ok else 'FALLO'}")
    return ok


def test_bell():
    # |Φ+⟩ = (|00⟩+|11⟩)/√2 : medir q1 fija q2
    psi = NormalForm.zero(2).apply_ry(1, np.pi / 2).apply_ry(2, np.pi, {1: 1})
    ok = True
    for b in (0, 1):
        bit, post, p = psi.measure(1, outcome=b)
        b2, _, p2 = post.measure(2)
        ok &= abs(p - 0.5) < 1e-9 and b2 == b and abs(p2 - 1) < 1e-9
    print(f"Bell: {'OK' if ok else 'FALLO'}")
    return ok


def _ref_gate(v, N, t, U, ctrls):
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


def _random_gate(N, rng):
    t = int(rng.integers(1, N + 1))
    others = [q for q in range(1, N + 1) if q != t]
    ctrls = {int(rng.choice(others)): 1} if others and rng.random() < 0.5 else {}
    a = rng.uniform(0, 2 * np.pi)
    if rng.random() < 0.4:
        ctrls = {c: 1 for c in ctrls if c < t}
        U = (np.diag([np.exp(-0.5j * a), np.exp(0.5j * a)]) if ctrls
             else np.diag([1, np.exp(1j * a)]))
        return ("rz", t, a, ctrls, U)
    c, s = np.cos(a / 2), np.sin(a / 2)
    return ("ry", t, a, ctrls, np.array([[c, -s], [s, c]]))


def test_mid_circuit():
    """Medida a mitad de circuito: puertas → medida → más puertas."""
    rng = np.random.default_rng(2024)
    bad = 0
    total = 200
    for _ in range(total):
        N = int(rng.integers(2, 6))
        psi = NormalForm.zero(N)
        v = np.zeros(1 << N, complex); v[0] = 1
        for step in range(3):
            for _ in range(int(rng.integers(1, 2 * N + 2))):
                kind, t, a, ctrls, U = _random_gate(N, rng)
                psi = (psi.apply_rz(t, a, ctrls) if kind == "rz"
                       else psi.apply_ry(t, a, ctrls))
                v = _ref_gate(v, N, t, U, ctrls)
            i = int(rng.integers(1, N + 1))
            b, psi, p = psi.measure(i, rng=rng)
            v, p_ref = project(v, N, i, b)
            if abs(p - p_ref) > 1e-6:
                bad += 1
                break
        if not same_up_to_phase(psi.to_statevector(), v):
            bad += 1
    print(f"medida a mitad de circuito: {total - bad}/{total} OK")
    return bad == 0


if __name__ == "__main__":
    results = [test_bell(), test_exact_projection(), test_mid_circuit(),
               test_repeat_and_chain(), test_born_statistics()]
    print("\nTODOS OK" if all(results) else "\nHAY FALLOS")
    sys.exit(0 if all(results) else 1)
