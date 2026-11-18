"""
test_exact_Nq.py
================

Verificación del fast path exacto generalizado para bloques de N ≥ 4 qubits.

Estrategia: para cada caso comparamos el resultado de _apply_gate_nq_exact
(vía el dispatch general en _apply_gate_data) con el método matricial exacto.

Ejecutar:
    python -m spheres.test_exact_Nq   (desde /home/claude)
    python test_exact_Nq.py           (desde /home/claude/spheres)
"""

import sys
import numpy as np
from itertools import combinations
sys.path.insert(0, "/home/claude")

from spheres._engine import (
    NormalFormData, _apply_gate_nq_exact, _extract_nfN_from_statevec,
    _build_state_data, _controlled_Ry_matrix, apply_gate, zero_data,
)
from spheres._codec import encode, decode
from spheres import Circuit, NormalForm
from spheres.gates import H, CNOT, CRy, Ry, X

ATOL = 2e-8    # N=4 tiene 15 ángulos; el error de cuantización acumula más

# ─── Utilidades ───────────────────────────────────────────────────────────────

def make_Nq(N: int, rng=None, seed=42) -> NormalFormData:
    """NormalFormData de N qubits con ángulos aleatorios."""
    if rng is None:
        rng = np.random.default_rng(seed)
    amp = np.array([encode(rng.uniform(0, np.pi / 2)) for _ in range(N)],
                   dtype=np.int32)
    ent: dict = {}
    for i in range(1, N + 1):
        for r in range(1, i):
            for S in combinations(range(1, i), r):
                val = rng.uniform(-np.pi / 4, np.pi / 4)
                ev = encode(val)
                if ev != 0:
                    ent[(frozenset(S), i)] = ev
    return NormalFormData(N=N, amp=amp, phase=np.zeros(N, dtype=np.int32),
                          ent_amp=ent)


def matrix_result(d: NormalFormData, target_l: int,
                  controls_l: dict, alpha: float) -> np.ndarray:
    v = _build_state_data(d)
    G = _controlled_Ry_matrix(d.N, target_l, controls_l, alpha)
    return G @ v


def check(label, d, target_l, controls_l, alpha, atol=ATOL):
    v_ref  = matrix_result(d, target_l, controls_l, alpha)
    d_new  = _apply_gate_nq_exact(d, target_l, controls_l, alpha)
    v_fast = _build_state_data(d_new)
    err    = np.max(np.abs(v_fast - v_ref))
    ok     = err < atol
    status = "OK" if ok else "FALLO"
    print(f"  [{status}] {label}  err={err:.2e}")
    if not ok:
        print(f"    ref ={v_ref}")
        print(f"    fast={v_fast}")
    return ok


# ─── Round-trip extractor general ────────────────────────────────────────────

def test_roundtrip_N(N: int, n_trials: int = 100) -> bool:
    print(f"\n=== Round-trip extractor N={N} ===")
    rng = np.random.default_rng(7 + N)
    n_ok = 0
    for _ in range(n_trials):
        d  = make_Nq(N, rng)
        v  = _build_state_data(d)
        d2 = _extract_nfN_from_statevec(v)
        v2 = _build_state_data(d2)
        err = np.max(np.abs(v2 - v))
        n_ok += err < 1e-11
    print(f"  {n_ok}/{n_trials} subtests OK  (tol=1e-11)")
    return n_ok == n_trials


# ─── Puertas N=4: Ry, CRy, CCRy, CCCRy ──────────────────────────────────────

def test_N4_simple_ry(n_trials: int = 50) -> bool:
    print("\n=== N=4: Ry simples (target ∈ {1,2,3,4}) ===")
    rng  = np.random.default_rng(17)
    alphas = [np.pi/3, np.pi/2, np.pi, -np.pi/4]
    results = []
    for target in range(1, 5):
        for alpha in alphas:
            for trial in range(n_trials):
                d   = make_Nq(4, rng)
                lbl = f"Ry(q{target}) α={alpha:.3f} trial={trial}"
                results.append(check(lbl, d, target, {}, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


def test_N4_cry(n_trials: int = 30) -> bool:
    print("\n=== N=4: CRy (1 control) ===")
    rng  = np.random.default_rng(31)
    alphas = [np.pi/3, np.pi/2, -np.pi/5]
    results = []
    for target in range(1, 5):
        for ctrl in range(1, 5):
            if ctrl == target:
                continue
            for alpha in alphas:
                for trial in range(n_trials):
                    d   = make_Nq(4, rng)
                    lbl = f"CRy({ctrl}→{target}) α={alpha:.3f} trial={trial}"
                    results.append(check(lbl, d, target, {ctrl: 1}, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


def test_N4_ccry(n_trials: int = 20) -> bool:
    print("\n=== N=4: CCRy (2 controles) ===")
    rng  = np.random.default_rng(53)
    alphas = [np.pi/2, np.pi, -np.pi/4]
    results = []
    for target in range(1, 5):
        for c1 in range(1, 5):
            for c2 in range(c1 + 1, 5):
                if target in (c1, c2):
                    continue
                for alpha in alphas:
                    for trial in range(n_trials):
                        d   = make_Nq(4, rng)
                        lbl = f"CCRy({c1},{c2}→{target}) α={alpha:.3f} t={trial}"
                        results.append(check(lbl, d, target, {c1: 1, c2: 1}, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


def test_N4_cccry(n_trials: int = 20) -> bool:
    print("\n=== N=4: CCCRy (3 controles → 1 target) ===")
    rng  = np.random.default_rng(71)
    alphas = [np.pi/4, np.pi, -np.pi/3]
    results = []
    for target in range(1, 5):
        ctrls = [q for q in range(1, 5) if q != target]
        ctrl_dict = {c: 1 for c in ctrls}
        for alpha in alphas:
            for trial in range(n_trials):
                d   = make_Nq(4, rng)
                lbl = f"CCCRy(3ctrl→{target}) α={alpha:.3f} t={trial}"
                results.append(check(lbl, d, target, ctrl_dict, alpha))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


# ─── Test N=5: round-trip + puertas representativas ──────────────────────────

def test_N5_roundtrip() -> bool:
    return test_roundtrip_N(5, n_trials=80)


def test_N5_gates(n_trials: int = 15) -> bool:
    print("\n=== N=5: puertas representativas ===")
    rng  = np.random.default_rng(97)
    alphas = [np.pi/2, np.pi, -np.pi/3]
    results = []
    cases = [
        (5, {}),
        (3, {1: 1}),
        (5, {2: 1, 4: 1}),
        (1, {2: 1, 3: 1, 4: 1}),
        (3, {1: 1, 2: 1, 4: 1, 5: 1}),
    ]
    for (target, ctrl) in cases:
        for alpha in alphas:
            for trial in range(n_trials):
                d   = make_Nq(5, rng)
                lbl = f"N5 ctrl={list(ctrl)} tgt={target} α={alpha:.3f} t={trial}"
                results.append(check(lbl, d, target, ctrl, alpha, atol=5e-8))
    ok = sum(results)
    print(f"  {ok}/{len(results)} subtests OK")
    return ok == len(results)


# ─── Test circuit de 4 qubits usando el dispatcher ───────────────────────────

def test_circuit_4q() -> bool:
    print("\n=== Circuito 4Q: GHZ-4 con apply_gate ===")
    # |0000⟩ → H(1) → CNOT(1→2) → CNOT(1→3) → CNOT(1→4) → (|0000⟩+|1111⟩)/√2
    c = Circuit(4)
    c.add(H(1)); c.add(CNOT(1, 2)); c.add(CNOT(1, 3)); c.add(CNOT(1, 4))
    psi  = c.run()
    probs = psi.probabilities()
    p0000 = probs.get("0000", 0.0)
    p1111 = probs.get("1111", 0.0)
    rest  = sum(v for k, v in probs.items() if k not in ("0000", "1111"))
    ok = abs(p0000 - 0.5) < 1e-8 and abs(p1111 - 0.5) < 1e-8 and rest < 1e-8
    print(f"  P(0000)={p0000:.6f}, P(1111)={p1111:.6f}, resto={rest:.2e}")
    print(f"  [{'OK' if ok else 'FALLO'}] GHZ-4")
    return ok


# ─── Test residuales = 0 para nQ ≥ 4 ─────────────────────────────────────────

def test_residuals_Nq() -> bool:
    print("\n=== Residuales exactos nQ ≥ 4 ===")
    d = zero_data(5)
    casos = [
        (2, {1: 1, 3: 1}, np.pi / 3),          # bloque 4
        (4, {1: 1, 2: 1, 3: 1}, np.pi / 2),    # bloque 4
        (5, {1: 1, 3: 1, 4: 1}, np.pi),         # bloque 5
    ]
    all_ok = True
    for target, ctrl, alpha in casos:
        d_new, info = apply_gate(d, 5, target, ctrl, alpha)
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
        ("Round-trip N=4",            lambda: test_roundtrip_N(4, 150)),
        ("Round-trip N=5",            test_N5_roundtrip),
        ("N=4 Ry simples",            test_N4_simple_ry),
        ("N=4 CRy (1 ctrl)",          test_N4_cry),
        ("N=4 CCRy (2 ctrl)",         test_N4_ccry),
        ("N=4 CCCRy (3 ctrl)",        test_N4_cccry),
        ("N=5 puertas repr.",         test_N5_gates),
        ("Circuito GHZ-4",            test_circuit_4q),
        ("Residuales exactos nQ≥4",   test_residuals_Nq),
    ]

    print("=" * 60)
    print("  Spheric QSimov — fast path exacto N generalizado")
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
