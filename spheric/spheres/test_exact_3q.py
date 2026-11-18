"""
test_exact_3q.py
================

Verificación del fast-path exacto para bloques de 3 qubits.

Estrategia: para cada caso comparamos el resultado de _apply_gate_3q_exact
con el método matricial (_controlled_Ry_matrix aplicado al statevec).

Ejecutar:
    python -m spheres.test_exact_3q   (desde /home/claude)
    python test_exact_3q.py           (desde /home/claude/spheres)
"""

import sys
import numpy as np
sys.path.insert(0, "/home/claude")

from spheres._engine import (
    NormalFormData, _apply_gate_3q_exact, _extract_nf3_from_statevec,
    _build_state_data, _controlled_Ry_matrix, apply_gate, zero_data,
)
from spheres._codec import encode, decode
from spheres import Circuit, NormalForm
from spheres.gates import H, CNOT, CRy, C0Ry, Ry, X

# ─── Tolerancia ───────────────────────────────────────────────────────────────

ATOL = 2e-9   # int32 quant. ≲7e-10 → margen ×2.8

# ─── Utilidades ───────────────────────────────────────────────────────────────

def make_3q(t1=0.0, t2=0.0, t3=0.0,
            t12=0.0, t13=0.0, t23=0.0, t123=0.0) -> NormalFormData:
    """Construye un NormalFormData de 3 qubits con los ángulos dados."""
    d = NormalFormData(
        N=3,
        amp=np.array([encode(t1), encode(t2), encode(t3)], dtype=np.int32),
        phase=np.zeros(3, dtype=np.int32),
    )
    for key, val in [
        ((frozenset({1}), 2), t12),
        ((frozenset({1}), 3), t13),
        ((frozenset({2}), 3), t23),
        ((frozenset({1, 2}), 3), t123),
    ]:
        v = encode(val)
        if v != 0:
            d.ent_amp[key] = v
    return d


def statevec(d: NormalFormData) -> np.ndarray:
    return _build_state_data(d)


def matrix_result(d: NormalFormData, target_l: int,
                  controls_l: dict, alpha: float) -> np.ndarray:
    v = _build_state_data(d)
    G = _controlled_Ry_matrix(d.N, target_l, controls_l, alpha)
    return G @ v


def check(label, d, target_l, controls_l, alpha):
    v_ref  = matrix_result(d, target_l, controls_l, alpha)
    d_new  = _apply_gate_3q_exact(d, target_l, controls_l, alpha)
    v_fast = statevec(d_new)
    err    = np.max(np.abs(v_fast - v_ref))
    ok     = err < ATOL
    status = "OK" if ok else "FALLO"
    print(f"  [{status}] {label}  err={err:.2e}")
    if not ok:
        print(f"    ref ={v_ref}")
        print(f"    fast={v_fast}")
    return ok


# ─── Conjuntos de parámetros de prueba ────────────────────────────────────────

T1S  = [np.pi/6, np.pi/4, np.pi/3]
T2S  = [np.pi/5, np.pi/4]
T3S  = [np.pi/7, np.pi/3]
T12S = [0.0, np.pi/6]
T13S = [0.0, np.pi/5]
T23S = [0.0, np.pi/8]
T123S = [0.0, np.pi/9]
ALPHAS = [np.pi/4, np.pi/2, np.pi, -np.pi/3]


def run_case(label_prefix, target_l, controls_l, t1s, t2s, t3s,
             t12s, t13s, t23s, t123s, alphas):
    results = []
    for t1 in t1s:
        for t2 in t2s:
            for t3 in t3s:
                for t12 in t12s:
                    for t13 in t13s:
                        for t23 in t23s:
                            for t123 in t123s:
                                for alpha in alphas:
                                    d = make_3q(t1,t2,t3,t12,t13,t23,t123)
                                    lbl = (f"{label_prefix} α={alpha:.3f} "
                                           f"t12={t12:.2f} t13={t13:.2f} "
                                           f"t23={t23:.2f} t123={t123:.2f}")
                                    results.append(check(lbl, d, target_l, controls_l, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


# ─── 3 Rotaciones simples ────────────────────────────────────────────────────

def test_ry_q3():
    print("\n=== Ry(q3) ===")
    return run_case("Ry(q3)", 3, {}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)

def test_ry_q2():
    print("\n=== Ry(q2) ===")
    return run_case("Ry(q2)", 2, {}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)

def test_ry_q1():
    print("\n=== Ry(q1) ===")
    return run_case("Ry(q1)", 1, {}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)


# ─── 6 Rotaciones con un control ─────────────────────────────────────────────

def test_cry_q1_q2():
    print("\n=== CRy(q1→q2) ===")
    return run_case("CRy(1→2)", 2, {1: 1}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)

def test_cry_q1_q3():
    print("\n=== CRy(q1→q3) ===")
    return run_case("CRy(1→3)", 3, {1: 1}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)

def test_cry_q2_q1():
    print("\n=== CRy(q2→q1) ===")
    return run_case("CRy(2→1)", 1, {2: 1}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)

def test_cry_q2_q3():
    print("\n=== CRy(q2→q3) ===")
    return run_case("CRy(2→3)", 3, {2: 1}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)

def test_cry_q3_q1():
    print("\n=== CRy(q3→q1) ===")
    return run_case("CRy(3→1)", 1, {3: 1}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)

def test_cry_q3_q2():
    print("\n=== CRy(q3→q2) ===")
    return run_case("CRy(3→2)", 2, {3: 1}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)


# ─── 3 Rotaciones con doble control ─────────────────────────────────────────

def test_ccry_q12_q3():
    print("\n=== CCRy(q1,q2→q3) ===")
    return run_case("CCRy(12→3)", 3, {1:1,2:1}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)

def test_ccry_q13_q2():
    print("\n=== CCRy(q1,q3→q2) ===")
    return run_case("CCRy(13→2)", 2, {1:1,3:1}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)

def test_ccry_q23_q1():
    print("\n=== CCRy(q2,q3→q1) ===")
    return run_case("CCRy(23→1)", 1, {2:1,3:1}, T1S, T2S, T3S, T12S, T13S, T23S, T123S, ALPHAS)


# ─── Test circuito GHZ ────────────────────────────────────────────────────────

def test_ghz():
    print("\n=== GHZ state: H(q1) + CNOT(q1→q2) + CNOT(q1→q3) ===")
    c = Circuit(3)
    c.add(H(1)); c.add(CNOT(1, 2)); c.add(CNOT(1, 3))
    psi  = c.run()
    probs = psi.probabilities()
    p000 = probs.get("000", 0.0)
    p111 = probs.get("111", 0.0)
    rest = sum(v for k, v in probs.items() if k not in ("000", "111"))
    ok = abs(p000 - 0.5) < 1e-8 and abs(p111 - 0.5) < 1e-8 and rest < 1e-8
    print(f"  P(000)={p000:.6f}, P(111)={p111:.6f}, resto={rest:.2e}")
    print(f"  [{'OK' if ok else 'FALLO'}] GHZ")
    return ok


# ─── Test extractor: round-trip ───────────────────────────────────────────────

def test_roundtrip():
    """_extract_nf3_from_statevec ∘ _build_state_data = identidad."""
    print("\n=== Round-trip extract → build ===")
    rng = np.random.default_rng(42)
    n_ok, n_tot = 0, 0
    for _ in range(200):
        t1  = rng.uniform(0, np.pi/2)
        t2  = rng.uniform(0, np.pi/2)
        t3  = rng.uniform(0, np.pi/2)
        t12 = rng.uniform(-np.pi/2, np.pi/2)
        t13 = rng.uniform(-np.pi/2, np.pi/2)
        t23 = rng.uniform(-np.pi/2, np.pi/2)
        t123 = rng.uniform(-np.pi/4, np.pi/4)
        d  = make_3q(t1, t2, t3, t12, t13, t23, t123)
        v  = _build_state_data(d)
        d2 = _extract_nf3_from_statevec(v)
        v2 = _build_state_data(d2)
        err = np.max(np.abs(v2 - v))
        n_ok += err < 1e-12
        n_tot += 1
    print(f"  {n_ok}/{n_tot} subtests OK")
    return n_ok == n_tot


# ─── Test residual = 0 para nQ=3 ─────────────────────────────────────────────

def test_residuals_3q():
    print("\n=== Residuales exactos para nQ=3 ===")
    d = zero_data(4)
    casos = [
        (2, {1: 1}, np.pi/3),
        (3, {2: 1}, np.pi/4),
        (3, {1: 1}, np.pi/2),
        (3, {1:1, 2:1}, np.pi),
    ]
    all_ok = True
    for target, ctrl, alpha in casos:
        d_new, info = apply_gate(d, 4, target, ctrl, alpha)
        res = info["residual"]
        ok  = res < 1e-14
        print(f"  target={target} ctrl={ctrl} α={alpha:.3f}  "
              f"block={info['block']} residual={res:.2e}  [{'OK' if ok else 'FALLO'}]")
        all_ok = all_ok and ok
        d = d_new
    return all_ok


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        ("Round-trip extractor",   test_roundtrip),
        ("Ry(q3)",                 test_ry_q3),
        ("Ry(q2)",                 test_ry_q2),
        ("Ry(q1)",                 test_ry_q1),
        ("CRy(q1→q2)",             test_cry_q1_q2),
        ("CRy(q1→q3)",             test_cry_q1_q3),
        ("CRy(q2→q1)",             test_cry_q2_q1),
        ("CRy(q2→q3)",             test_cry_q2_q3),
        ("CRy(q3→q1)",             test_cry_q3_q1),
        ("CRy(q3→q2)",             test_cry_q3_q2),
        ("CCRy(q1,q2→q3)",         test_ccry_q12_q3),
        ("CCRy(q1,q3→q2)",         test_ccry_q13_q2),
        ("CCRy(q2,q3→q1)",         test_ccry_q23_q1),
        ("GHZ state",              test_ghz),
        ("Residuales exactos 3Q",  test_residuals_3q),
    ]

    print("=" * 60)
    print("  Spheric QSimov — fast path exacto N=3")
    print("=" * 60)

    summary = []
    for name, fn in tests:
        try:
            passed = fn()
        except Exception as e:
            import traceback
            print(f"  ERROR en {name}: {e}")
            traceback.print_exc()
            passed = False
        summary.append((name, passed))

    print("\n" + "=" * 60)
    print("  RESUMEN")
    print("=" * 60)
    all_ok = True
    for name, ok in summary:
        mark = "✓" if ok else "✗"
        print(f"  {mark}  {name}")
        all_ok = all_ok and ok
    print("=" * 60)
    print(f"  {'TODOS OK' if all_ok else 'HAY FALLOS'}")
    print("=" * 60)
    sys.exit(0 if all_ok else 1)
