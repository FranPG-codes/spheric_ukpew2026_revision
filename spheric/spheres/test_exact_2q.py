"""
test_exact_2q.py
================

Verificación de los fast-paths exactos para bloques de 1 y 2 qubits.

Estrategia: para cada caso, comparamos el resultado del fast-path (residual=0)
con el resultado del método matricial (build_state + _controlled_Ry_matrix)
calculado directamente sobre el vector de amplitudes.

Ejecutar:
    python -m spheres.test_exact_2q   (desde /home/claude)
    python test_exact_2q.py           (desde /home/claude/spheres)
"""

import sys
import numpy as np
sys.path.insert(0, "/home/claude")

from spheres._engine import (
    NormalFormData, _apply_gate_2q_exact, _apply_gate_1q_exact,
    _build_state_data, _controlled_Ry_matrix, apply_gate, zero_data,
    _extract_to_data,
)
from spheres._codec import encode, decode
from spheres import Circuit, NormalForm
from spheres.gates import H, CNOT, CRy, C0Ry, Ry, X

# ─── Utilidades ───────────────────────────────────────────────────────────────

ATOL = 2e-9    # tolerancia: cuantización int32 máx ~1.46e-9 rad → error amplitud ≲7e-10

def make_2q(theta1, theta2, theta12=0.0) -> NormalFormData:
    """Construye un NormalFormData de 2 qubits con los ángulos dados (en float)."""
    d = NormalFormData(
        N=2,
        amp=np.array([encode(theta1), encode(theta2)], dtype=np.int32),
        phase=np.zeros(2, dtype=np.int32),
    )
    v = encode(theta12)
    if v != 0:
        d.ent_amp[(frozenset({1}), 2)] = v
    return d


def matrix_result(d: NormalFormData, target_l: int, controls_l: dict, alpha: float) -> np.ndarray:
    """Aplica la puerta por el método matricial y devuelve el nuevo vector."""
    v = _build_state_data(d)
    G = _controlled_Ry_matrix(d.N, target_l, controls_l, alpha)
    return G @ v


def statevec(d: NormalFormData) -> np.ndarray:
    return _build_state_data(d)


def check(label, d: NormalFormData, target_l: int, controls_l: dict, alpha: float):
    """
    Compara fast-path vs método matricial.
    Imprime OK o FALLO con detalles.
    """
    v_ref   = matrix_result(d, target_l, controls_l, alpha)
    d_new   = _apply_gate_2q_exact(d, target_l, controls_l, alpha)
    v_fast  = statevec(d_new)
    err     = np.max(np.abs(v_fast - v_ref))
    status  = "OK" if err < ATOL else "FALLO"
    print(f"  [{status}] {label}  |  err={err:.2e}")
    if status == "FALLO":
        print(f"         ref  = {v_ref}")
        print(f"         fast = {v_fast}")
    return status == "OK"


# ─── Test 1: nQ = 1 fast path ─────────────────────────────────────────────────

def test_1q():
    print("\n=== Caso 1Q: rotación local ===")
    passed = 0
    total  = 0
    for theta in [0.0, np.pi/6, np.pi/3, np.pi/2, 2*np.pi/3]:
        for alpha in [np.pi/4, np.pi/2, np.pi, -np.pi/3]:
            d = NormalFormData(
                N=1,
                amp=np.array([encode(theta)], dtype=np.int32),
                phase=np.zeros(1, dtype=np.int32),
            )
            v_ref  = matrix_result(NormalFormData(N=1, amp=d.amp.copy(),
                                                  phase=d.phase.copy()),
                                   1, {}, alpha)
            d_new  = _apply_gate_1q_exact(d, alpha)
            v_fast = _build_state_data(d_new)
            err = np.max(np.abs(v_fast - v_ref))
            ok  = err < ATOL
            if not ok:
                print(f"  [FALLO] θ={theta:.4f} α={alpha:.4f}  err={err:.2e}")
                print(f"    ref={v_ref}, fast={v_fast}")
            passed += ok
            total  += 1
    print(f"  {passed}/{total} subtests OK")
    return passed == total


# ─── Test 2: Caso 2 — Ry(α) sobre q2 ─────────────────────────────────────────

def test_case2():
    print("\n=== Caso 2: Ry(α) sobre q2 ===")
    results = []
    for t1 in [0.1, np.pi/4, np.pi/3]:
        for t2 in [0.2, np.pi/5]:
            for t12 in [0.0, np.pi/6, -np.pi/4]:
                for alpha in [np.pi/4, np.pi/2, np.pi]:
                    d = make_2q(t1, t2, t12)
                    results.append(check(
                        f"Ry(q2,{alpha:.3f})  t1={t1:.2f} t12={t12:.2f}",
                        d, 2, {}, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


# ─── Test 3a: CRy(q1→q2), control |1⟩ ───────────────────────────────────────

def test_case3a():
    print("\n=== Caso 3a: CRy(q1→q2), control |1⟩ ===")
    results = []
    for t1 in [np.pi/6, np.pi/4, np.pi/3]:
        for t2 in [0.2, np.pi/5]:
            for t12 in [0.0, np.pi/6]:
                for alpha in [np.pi/4, np.pi, -np.pi/3]:
                    d = make_2q(t1, t2, t12)
                    results.append(check(
                        f"CRy(1→2,{alpha:.3f})  t1={t1:.2f} t12={t12:.2f}",
                        d, 2, {1: 1}, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


# ─── Test 3b: C0Ry(q1→q2), control |0⟩ ──────────────────────────────────────

def test_case3b():
    print("\n=== Caso 3b: C0Ry(q1→q2), control |0⟩ ===")
    results = []
    for t1 in [np.pi/6, np.pi/4, np.pi/3]:
        for t2 in [0.2, np.pi/5]:
            for t12 in [0.0, np.pi/6]:
                for alpha in [np.pi/4, np.pi, -np.pi/3]:
                    d = make_2q(t1, t2, t12)
                    results.append(check(
                        f"C0Ry(1→2,{alpha:.3f})  t1={t1:.2f} t12={t12:.2f}",
                        d, 2, {1: 0}, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


# ─── Test 1q-root: Caso 1 — Ry(α) sobre q1 ───────────────────────────────────

def test_case1():
    print("\n=== Caso 1: Ry(α) sobre q1 ===")
    results = []
    for t1 in [0.0, np.pi/6, np.pi/4, np.pi/3, np.pi/2]:
        for t2 in [0.2, np.pi/5]:
            for t12 in [0.0, np.pi/6, -np.pi/4]:
                for alpha in [np.pi/4, np.pi/2, np.pi, -np.pi/3]:
                    d = make_2q(t1, t2, t12)
                    results.append(check(
                        f"Ry(q1,{alpha:.3f})  t1={t1:.2f} t12={t12:.2f}",
                        d, 1, {}, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


# ─── Test 4a: CRy(q2→q1), control |1⟩ ───────────────────────────────────────

def test_case4a():
    print("\n=== Caso 4a: CRy(q2→q1), control |1⟩ ===")
    results = []
    for t1 in [np.pi/6, np.pi/4, np.pi/3]:
        for t2 in [np.pi/6, np.pi/4]:
            for t12 in [0.0, np.pi/6]:
                for alpha in [np.pi/4, np.pi/2, np.pi]:
                    d = make_2q(t1, t2, t12)
                    results.append(check(
                        f"CRy(2→1,{alpha:.3f})  t1={t1:.2f} t12={t12:.2f}",
                        d, 1, {2: 1}, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


# ─── Test 4b: C0Ry(q2→q1), control |0⟩ ──────────────────────────────────────

def test_case4b():
    print("\n=== Caso 4b: C0Ry(q2→q1), control |0⟩ ===")
    results = []
    for t1 in [np.pi/6, np.pi/4, np.pi/3]:
        for t2 in [np.pi/6, np.pi/4]:
            for t12 in [0.0, np.pi/6]:
                for alpha in [np.pi/4, np.pi/2, np.pi]:
                    d = make_2q(t1, t2, t12)
                    results.append(check(
                        f"C0Ry(2→1,{alpha:.3f})  t1={t1:.2f} t12={t12:.2f}",
                        d, 1, {2: 0}, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


# ─── Test circuito Bell ───────────────────────────────────────────────────────

def test_bell():
    print("\n=== Bell state: H(q1) + CNOT(q1→q2) ===")
    c = Circuit(2)
    c.add(H(1))
    c.add(CNOT(1, 2))
    psi = c.run()
    probs = psi.probabilities()
    sv = psi.to_statevector()

    p00 = probs.get("00", 0.0)
    p11 = probs.get("11", 0.0)
    p01 = probs.get("01", 0.0)
    p10 = probs.get("10", 0.0)

    ok = (abs(p00 - 0.5) < 1e-8 and abs(p11 - 0.5) < 1e-8
          and abs(p01) < 1e-8 and abs(p10) < 1e-8)
    print(f"  P(00)={p00:.6f}, P(11)={p11:.6f}, P(01)={p01:.6f}, P(10)={p10:.6f}")
    sv_ref = np.array([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)])
    sv_err = np.max(np.abs(np.abs(sv) - np.abs(sv_ref)))
    print(f"  statevector err = {sv_err:.2e}")
    print(f"  [{'OK' if ok else 'FALLO'}] Bell state")
    return ok


# ─── Test circuito GHZ (3 qubits) ────────────────────────────────────────────

def test_ghz():
    print("\n=== GHZ state: H(q1) + CNOT(q1→q2) + CNOT(q1→q3) ===")
    c = Circuit(3)
    c.add(H(1))
    c.add(CNOT(1, 2))
    c.add(CNOT(1, 3))
    psi = c.run()
    probs = psi.probabilities()
    sv   = psi.to_statevector()

    p000 = probs.get("000", 0.0)
    p111 = probs.get("111", 0.0)
    rest = sum(v for k, v in probs.items() if k not in ("000", "111"))

    ok = abs(p000 - 0.5) < 1e-8 and abs(p111 - 0.5) < 1e-8 and rest < 1e-8
    print(f"  P(000)={p000:.6f}, P(111)={p111:.6f}, resto={rest:.2e}")
    print(f"  [{'OK' if ok else 'FALLO'}] GHZ state")
    return ok


# ─── Test productos arbitrarios ───────────────────────────────────────────────

def test_product_circuit():
    """Estado producto: varias Ry locales, resultado exacto."""
    print("\n=== Estado producto: Ry locales en circuito 3Q ===")
    angles = [np.pi/5, np.pi/3, np.pi/7]
    c = Circuit(3)
    for q, a in enumerate(angles, 1):
        c.add(Ry(q, 2 * a))   # alpha = 2*theta → after one gate: θ' = a
    psi = c.run()
    sv  = psi.to_statevector()
    # Estado exacto esperado (producto)
    sv_ref = np.array([1.0])
    for a in angles:
        sv_ref = np.kron(sv_ref, np.array([np.cos(a), np.sin(a)]))
    err = np.max(np.abs(sv - sv_ref))
    ok = err < ATOL
    print(f"  err = {err:.2e}  [{'OK' if ok else 'FALLO'}]")
    return ok


# ─── Test apply_gate (interfaz pública) ───────────────────────────────────────

def test_apply_gate_residuals():
    """apply_gate debe reportar residual=0 para nQ<=2."""
    print("\n=== Residuales exactos (residual=0 para nQ≤2) ===")
    d = zero_data(3)
    casos = [
        (1, {}, np.pi/4),        # nQ=1
        (2, {}, np.pi/3),        # nQ=1
        (3, {}, np.pi/5),        # nQ=1
        (2, {1: 1}, np.pi/2),    # nQ=2 (sin entrelazamiento previo → solo {1,2})
        (3, {2: 1}, np.pi),      # nQ=2
    ]
    all_ok = True
    for target, controls, alpha in casos:
        d_new, info = apply_gate(d, 3, target, controls, alpha)
        res = info["residual"]
        ok  = res < 1e-14
        print(f"  target={target} ctrl={controls} α={alpha:.3f}  "
              f"block={info['block']} residual={res:.2e}  [{'OK' if ok else 'FALLO'}]")
        all_ok = all_ok and ok
        d = d_new
    return all_ok


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        ("1Q fast path",       test_1q),
        ("Caso 2: Ry(q2)",     test_case2),
        ("Caso 3a: CRy(1→2)",  test_case3a),
        ("Caso 3b: C0Ry(1→2)", test_case3b),
        ("Caso 1: Ry(q1)",     test_case1),
        ("Caso 4a: CRy(2→1)",  test_case4a),
        ("Caso 4b: C0Ry(2→1)", test_case4b),
        ("Bell state",         test_bell),
        ("GHZ state",          test_ghz),
        ("Producto circuito",  test_product_circuit),
        ("Residuales exactos", test_apply_gate_residuals),
    ]

    print("=" * 60)
    print("  Spheric QSimov — verificación fast paths exactos 1Q/2Q")
    print("=" * 60)

    summary = []
    for name, fn in tests:
        try:
            passed = fn()
        except Exception as e:
            print(f"  ERROR en {name}: {e}")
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
