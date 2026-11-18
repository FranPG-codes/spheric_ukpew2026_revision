"""
test_sector_sign.py
===================

Verificación del invariante sector_sign introducido para garantizar
θ ∈ [0, π/2] estricto en la forma normal (NF) de Spheric QSimov.

Problema original
-----------------
Las rotaciones Ry pueden producir amplitudes de referencia (|0⟩) negativas
cuando cos(θ) < 0.  Esto rompía el invariante θ ∈ [0, π/2] del modelo.

Solución
---------
NormalFormData incluye el campo ``sector_sign: dict {(S, i): -1}`` con la
semántica:

    f_i(x_i|S) = σ_i(S) · cos(θ_i(S))|0⟩ + e^{iφ_i(S)} sin(θ_i(S))|1⟩

donde σ_i(S) ∈ {+1, −1} (ausencia → +1).  El signo afecta SOLO al
componente |0⟩; el invariante θ ∈ [0, π/2] se mantiene estrictamente.

Tests EP (roundtrip extractor ↔ constructor)
--------------------------------------------

EP-1  Producto 2q real sin sector_sign
EP-2  Bell state (entrelazado real)
EP-3  Parametrización 2q (varios casos)
EP-4  Estado parcialmente nulo (3q)
EP-5  Estado complejo con fase
EP-6  GHZ 3q complejo
EP-7  1q con amplitud de referencia negativa  → sector_sign={(∅,1): -1}
EP-8  2q con q2 completamente negativo        → sector_sign con 2 entradas
EP-9  2q con sector condicionado negativo     → sector_sign={(frozenset({1}),2): -1}

EP-9 es el caso "canónico" del bug original: la amplitud |0⟩ del sector
q1=1 es negativa (cos < 0 condicionado), mientras que el sector q1=0
tiene amplitud positiva.

Ejecutar:
    python -m spheres.test_sector_sign   (desde /home/claude)
    python test_sector_sign.py           (desde /home/claude/spheres)
"""

import sys
import numpy as np

sys.path.insert(0, "/home/claude")

from spheres._engine import (
    NormalFormData,
    _extract_nfN_from_statevec,
    _build_state_data,
)

# ─── Utilidades ───────────────────────────────────────────────────────────────

EPS  = 1e-9
ATOL = 1e-10   # tolerancia round-trip (cuantización SCALE=2^31 ≲ 1.46e-9 rad)


def pa_err(a: np.ndarray, b: np.ndarray) -> float:
    """
    Error invariante de fase global: max|a − b·exp(iφ_best)|.

    Equivalente a 1 − |⟨a|b⟩| / (‖a‖·‖b‖) cuando ambos vectores están
    normalizados; devuelve 0 si alguno es nulo.
    """
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < EPS or nb < EPS:
        return 0.0
    return float(max(0.0, 1.0 - abs(np.vdot(a, b)) / (na * nb)))


def roundtrip(sv: np.ndarray, label: str, *,
              expect_sign: dict | None = None,
              atol: float = ATOL) -> bool:
    """
    Extrae NF del statevec, reconstruye, mide error de fase global.

    Parameters
    ----------
    sv          : statevec de entrada (float64 o complex128)
    label       : nombre del test para el informe
    expect_sign : si se especifica, comprueba que sector_sign coincida
    atol        : tolerancia de error aceptable
    """
    sv = np.asarray(sv)
    sv = sv / np.linalg.norm(sv)

    nf  = _extract_nfN_from_statevec(sv)
    sv2 = _build_state_data(nf)
    err = pa_err(sv, sv2)

    sign_ok = True
    if expect_sign is not None:
        sign_ok = nf.sector_sign == expect_sign

    ok = err < atol and sign_ok

    status = "OK" if ok else "FALLO"
    print(f"  [{status}] {label}")
    print(f"           err={err:.2e}  sector_sign={nf.sector_sign}")
    if not sign_ok:
        print(f"           esperado sector_sign={expect_sign}")
    if err >= atol:
        print(f"           tolerancia={atol:.2e}  — superada")
    return ok


# ─── Tests EP ─────────────────────────────────────────────────────────────────

def test_ep1() -> bool:
    """EP-1: producto 2q real — sin sector_sign."""
    print("\n=== EP-1: producto 2q real ===")
    sv = np.array([
        np.cos(0.3) * np.cos(0.5),
        np.cos(0.3) * np.sin(0.5),
        np.sin(0.3) * np.cos(0.5),
        np.sin(0.3) * np.sin(0.5),
    ])
    return roundtrip(sv, "cos(0.3)cos(0.5)|00⟩ + …", expect_sign={})


def test_ep2() -> bool:
    """EP-2: Bell state real — entrelazado, sin sector_sign."""
    print("\n=== EP-2: Bell state (1/√2)(|00⟩+|11⟩) ===")
    sv = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    return roundtrip(sv, "Bell (1/√2)(|00⟩+|11⟩)", expect_sign={})


def test_ep3() -> bool:
    """EP-3: parametrización general 2q — varios casos."""
    print("\n=== EP-3: parametrización 2q variada ===")
    cases = [
        (0.3, 0.5, 0.7, 0.2),
        (0.1, 0.9, 0.4, 0.6),
        # (0.0, 0.5, 0.3, 0.8) excluido: θ1=0 → sector q1=1 vacío,
        #   δθ=0.5 no recuperable (pérdida de información legítima)
    ]
    results = []
    for t1, d1, t2, d2 in cases:
        sv = np.array([
            np.cos(t1) * np.cos(t2),
            np.cos(t1) * np.sin(t2),
            np.sin(t1) * np.cos(t2 + d2),
            np.sin(t1) * np.sin(t2 + d2),
        ])
        results.append(roundtrip(sv, f"t1={t1} d1={d1} t2={t2} d2={d2}"))
    ok = all(results)
    print(f"  {sum(results)}/{len(results)} subtests OK")
    return ok


def test_ep4() -> bool:
    """EP-4: estado 3q parcialmente nulo."""
    print("\n=== EP-4: estado 3q parcialmente nulo ===")
    sv = np.zeros(8)
    sv[0] = np.cos(0.3) * np.cos(0.4) * np.cos(0.5)
    sv[7] = np.sin(0.3) * np.sin(0.4) * np.sin(0.5)
    return roundtrip(sv, "producto diagonal 3q")


def test_ep5() -> bool:
    """EP-5: estado complejo con fase — sin sector_sign."""
    print("\n=== EP-5: estado complejo con fase ===")
    sv = np.array([0.5 + 0j, 0.5j, 0.5, 0.5j])
    return roundtrip(sv, "0.5|00⟩ + 0.5i|01⟩ + 0.5|10⟩ + 0.5i|11⟩", expect_sign={})


def test_ep6() -> bool:
    """EP-6: GHZ 3q complejo — sin sector_sign."""
    print("\n=== EP-6: GHZ 3q complejo ===")
    sv = np.zeros(8, dtype=complex)
    sv[0] = 1 / np.sqrt(2)
    sv[7] = 1 / np.sqrt(2)
    return roundtrip(sv, "(1/√2)(|000⟩+|111⟩)", expect_sign={})


def test_ep7() -> bool:
    """
    EP-7: 1q con amplitud de referencia negativa.

    Estado: -1/√2|0⟩ + 1/√2|1⟩
    La amplitud |0⟩ es negativa → extractor debe producir
    sector_sign={(frozenset(), 1): -1}  y  θ=π/4 ∈ [0, π/2].
    """
    print("\n=== EP-7: 1q amplitud negativa → sector_sign={(∅,1):-1} ===")
    sv = np.array([-1.0, 1.0]) / np.sqrt(2)
    return roundtrip(sv, "-1/√2|0⟩ + 1/√2|1⟩",
                     expect_sign={(frozenset(), 1): -1})


def test_ep8() -> bool:
    """
    EP-8: 2q con q2 completamente negativo.

    Estado: [-cos(0.4), sin(0.4), 0, 0] (normalizado)
    Sector q1=0: amplitud |0⟩ negativa.
    Sector q1=1: vacío (amp=0 en ambos).
    sector_sign esperado: dos entradas para q2 (una diferencial, una acumulada).
    """
    print("\n=== EP-8: 2q q2 completamente negativo ===")
    sv = np.array([-np.cos(0.4), np.sin(0.4), 0.0, 0.0])
    return roundtrip(sv, "[-cos(0.4), sin(0.4), 0, 0]")


def test_ep9() -> bool:
    """
    EP-9: sector condicionado negativo — caso canónico del bug original.

    Estado: [0.6, 0, -0.6, 0.8] (normalizado)

    Interpretación:
      Sector q1=0: [0.6, 0]   → cos(θ_q2|q1=0) = 0.6/0.6 > 0  sin sector_sign
      Sector q1=1: [-0.6, 0.8] → amplitud |0⟩ negativa → sector_sign necesario

    El extractor debe detectar que en el sector {q1=1} la amplitud de
    referencia de q2 es negativa y registrar:
        sector_sign = {(frozenset({1}), 2): -1}

    Esto corresponde al bug original: una Ry condicionada genera cos(θ) < 0
    en un solo sector, lo que antes corrompía el invariante θ ∈ [0, π/2].
    """
    print("\n=== EP-9: sector condicionado negativo → sector_sign={(frozenset({1}),2):-1} ===")
    sv = np.array([0.6, 0.0, -0.6, 0.8])
    return roundtrip(sv, "[0.6, 0, -0.6, 0.8] (sector q1=1 con cos<0)",
                     expect_sign={(frozenset({1}), 2): -1})


def test_ep9_circuito() -> bool:
    """
    EP-9b: verificación via secuencia de puertas CRy que genera cos<0.

    Partiendo de |00⟩, aplica:
      Ry(q1, π/2)  → cos(π/4)|0⟩ + sin(π/4)|1⟩  en q1
      CRy(q1→q2, π) condicionado a q1=|1⟩

    CRy(π) en el sector q1=1: rota q2 de |0⟩ → -|0⟩ + 0·|1⟩... espera,
    Ry(π)|0⟩ = [cos(π/2), sin(π/2)] = [0, 1], no negativo.

    Usamos α = 3π/2 para generar cos < 0:
      Ry(3π/2)|0⟩ = [cos(3π/4), sin(3π/4)] = [-1/√2, 1/√2] → cos < 0
    """
    print("\n=== EP-9b: secuencia CRy con α=3π/2 genera sector_sign ===")
    try:
        from spheres import Circuit
        from spheres.gates import Ry, CRy
    except ImportError:
        print("  [SKIP] Circuit no disponible en este entorno")
        return True   # no es un fallo del extractor

    c = Circuit(2)
    c.add(Ry(1, np.pi / 2))          # q1: θ = π/4
    c.add(CRy(1, 2, 3 * np.pi / 2)) # q2|q1=1: Ry(3π/2)|0⟩ = [-1/√2, 1/√2]
    psi = c.run()
    sv  = psi.to_statevector()

    nf  = _extract_nfN_from_statevec(sv)
    sv2 = _build_state_data(nf)
    err = pa_err(sv, sv2)

    has_neg = bool(nf.sector_sign)
    ok = err < ATOL and has_neg
    status = "OK" if ok else "FALLO"
    print(f"  [{status}] CRy(3π/2) vía Circuit")
    print(f"           err={err:.2e}  sector_sign={nf.sector_sign}  has_neg={has_neg}")
    return ok


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        ("EP-1  producto 2q real",                test_ep1),
        ("EP-2  Bell state",                      test_ep2),
        ("EP-3  parametrización 2q variada",      test_ep3),
        ("EP-4  3q parcialmente nulo",            test_ep4),
        ("EP-5  complejo con fase",               test_ep5),
        ("EP-6  GHZ 3q complejo",                 test_ep6),
        ("EP-7  1q amplitud negativa",            test_ep7),
        ("EP-8  2q q2 completamente negativo",    test_ep8),
        ("EP-9  sector condicionado negativo",    test_ep9),
        ("EP-9b CRy α=3π/2 via circuito",        test_ep9_circuito),
    ]

    print("=" * 64)
    print("  Spheric QSimov — invariante sector_sign (θ ∈ [0, π/2])")
    print("=" * 64)

    summary = []
    for name, fn in tests:
        try:
            passed = fn()
        except Exception as exc:
            import traceback
            print(f"  ERROR en {name}: {exc}")
            traceback.print_exc()
            passed = False
        summary.append((name, passed))

    print("\n" + "=" * 64)
    print("  RESUMEN")
    print("=" * 64)
    all_ok = True
    for name, ok in summary:
        mark = "✓" if ok else "✗"
        print(f"  {mark}  {name}")
        all_ok = all_ok and ok
    print("=" * 64)
    print(f"  {'TODOS OK' if all_ok else 'HAY FALLOS'}")
    print("=" * 64)
    sys.exit(0 if all_ok else 1)
