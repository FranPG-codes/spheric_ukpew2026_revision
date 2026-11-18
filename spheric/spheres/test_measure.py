"""
test_measure.py
===============

Verificación del módulo spheres/measure.py.

Cubre:
  M-1   prob_qubit1 — estado |0⟩  (P(0)=1, P(1)=0)
  M-2   prob_qubit1 — estado |+⟩  (P(0)=P(1)=0.5)
  M-3   prob_qubit1 == prob_conditional(nf, 1, frozenset())
  M-4   prob_conditional — estado producto 2Q, sin entrelazamiento
  M-5   prob_conditional — estado entrelazado (Bell NF directo)
  M-6   probs() — distribución completa Bell NF  ({(0,0):0.5,(1,1):0.5})
  M-7   probs() — distribución completa GHZ 3Q  ({(0,0,0):0.5,(1,1,1):0.5})
  M-8   probs() suman 1 para estados aleatorios de producto
  M-9   marginal_prob consistente con probs()
  M-10  prob p0+p1 = 1 para todos los qubits (Bell y GHZ)
  M-11  sample seed — reproducibilidad
  M-12  sample distribución estadística → Bell  (χ² tipo)
  M-13  sample n_qubits (Measure-First) — marginal coincide con probs()
  M-14  sample Bell via Circuit — coincide con probs() manual

Ejecutar:
    python -m spheres.test_measure   (desde /home/claude)
    python test_measure.py           (desde /home/claude/spheres)
"""

import sys
import math
import numpy as np
from itertools import combinations

sys.path.insert(0, "/home/claude")

from spheres._engine import NormalFormData
from spheres._codec import encode, decode
from spheres.measure import (
    prob_qubit1,
    prob_conditional,
    marginal_prob,
    sample,
    probs,
)
from spheres import Circuit
from spheres.gates import H, CNOT

# ─── Constantes ───────────────────────────────────────────────────────────────

ATOL = 1e-7          # tolerancia para probabilidades (acumulación de int32)
STAT_SHOTS = 50_000  # muestras para test estadístico

# ─── Constructores de estados NF ─────────────────────────────────────────────

def make_1q(theta: float) -> NormalFormData:
    """1 qubit: cos(θ)|0⟩ + sin(θ)|1⟩."""
    return NormalFormData(
        N=1,
        amp=np.array([encode(theta)], dtype=np.int32),
        phase=np.zeros(1, dtype=np.int32),
    )


def make_product(thetas: list) -> NormalFormData:
    """Estado producto N qubits: ⊗ (cos(θᵢ)|0⟩ + sin(θᵢ)|1⟩)."""
    N = len(thetas)
    return NormalFormData(
        N=N,
        amp=np.array([encode(t) for t in thetas], dtype=np.int32),
        phase=np.zeros(N, dtype=np.int32),
    )


def make_bell_nf() -> NormalFormData:
    """
    Bell |Φ+⟩ = (|00⟩ + |11⟩)/√2 en forma normal directa.

    θ₁(∅) = π/4   → P(x₁=0)=P(x₁=1)=0.5
    θ₂(∅) = 0     → P(x₂=0 | x₁=0) = 1
    θ₂({1}) = π/2  → P(x₂=1 | x₁=1) = 1
    """
    d = NormalFormData(
        N=2,
        amp=np.array([encode(np.pi / 4), encode(0.0)], dtype=np.int32),
        phase=np.zeros(2, dtype=np.int32),
    )
    d.ent_amp[(frozenset({1}), 2)] = encode(np.pi / 2)
    return d


def make_ghz_nf() -> NormalFormData:
    """
    GHZ |Ψ⟩ = (|000⟩ + |111⟩)/√2 en forma normal directa.

    θ₁(∅)   = π/4   → P(x₁=0)=P(x₁=1)=0.5
    θ₂(∅)   = 0     → P(x₂=0 | x₁=0) = 1
    θ₂({1}) = π/2   → P(x₂=1 | x₁=1) = 1
    θ₃(∅)   = 0     → P(x₃=0 | x₁=0,x₂=0) = 1
    θ₃({1,2})= π/2  → P(x₃=1 | x₁=1,x₂=1) = 1
    """
    d = NormalFormData(
        N=3,
        amp=np.array([encode(np.pi / 4), encode(0.0), encode(0.0)], dtype=np.int32),
        phase=np.zeros(3, dtype=np.int32),
    )
    d.ent_amp[(frozenset({1}),   2)] = encode(np.pi / 2)
    d.ent_amp[(frozenset({1, 2}), 3)] = encode(np.pi / 2)
    return d


# ─── Utilidades ───────────────────────────────────────────────────────────────

def _ok(cond: bool, label: str) -> bool:
    print(f"  [{'OK' if cond else 'FALLO'}] {label}")
    return cond


# ─────────────────────────────────────────────────────────────────────────────
# M-1: prob_qubit1 — estado |0⟩
# ─────────────────────────────────────────────────────────────────────────────

def test_m1_prob_qubit1_zero():
    print("\n=== M-1: prob_qubit1 — |0⟩ ===")
    nf = make_1q(0.0)
    p0, p1 = prob_qubit1(nf)
    ok_p0 = abs(p0 - 1.0) < ATOL
    ok_p1 = abs(p1 - 0.0) < ATOL
    ok = _ok(ok_p0 and ok_p1,
             f"P(0)={p0:.8f} ≈ 1, P(1)={p1:.8f} ≈ 0")
    return ok


# ─────────────────────────────────────────────────────────────────────────────
# M-2: prob_qubit1 — estado |+⟩  (theta = π/4)
# ─────────────────────────────────────────────────────────────────────────────

def test_m2_prob_qubit1_plus():
    print("\n=== M-2: prob_qubit1 — |+⟩ (θ=π/4) ===")
    nf = make_1q(np.pi / 4)
    p0, p1 = prob_qubit1(nf)
    ok_p0 = abs(p0 - 0.5) < ATOL
    ok_p1 = abs(p1 - 0.5) < ATOL
    ok = _ok(ok_p0 and ok_p1,
             f"P(0)={p0:.8f} ≈ 0.5, P(1)={p1:.8f} ≈ 0.5")
    return ok


# ─────────────────────────────────────────────────────────────────────────────
# M-3: prob_qubit1 == prob_conditional(nf, 1, frozenset())
# ─────────────────────────────────────────────────────────────────────────────

def test_m3_qubit1_vs_conditional():
    print("\n=== M-3: prob_qubit1 == prob_conditional(i=1, S=∅) ===")
    results = []
    for theta in [0.0, np.pi/6, np.pi/4, np.pi/3, np.pi/2]:
        nf = make_1q(theta)
        p0_a, p1_a = prob_qubit1(nf)
        p0_b, p1_b = prob_conditional(nf, 1, frozenset())
        ok = abs(p0_a - p0_b) < ATOL and abs(p1_a - p1_b) < ATOL
        results.append(ok)
        if not ok:
            print(f"    θ={theta:.4f}: qubit1=({p0_a},{p1_a}) cond=({p0_b},{p1_b})")
    ok_all = all(results)
    _ok(ok_all, f"{sum(results)}/{len(results)} ángulos OK")
    return ok_all


# ─────────────────────────────────────────────────────────────────────────────
# M-4: prob_conditional — producto 2Q sin entrelazamiento
# ─────────────────────────────────────────────────────────────────────────────

def test_m4_conditional_product():
    print("\n=== M-4: prob_conditional — producto 2Q, sin entrelazamiento ===")
    t1, t2 = np.pi / 5, np.pi / 3
    nf = make_product([t1, t2])
    results = []

    # Qubit 2, S=∅: P(x₂=0) = cos²(t2), P(x₂=1) = sin²(t2)
    p0_s0, p1_s0 = prob_conditional(nf, 2, frozenset())
    ok_s0 = (abs(p0_s0 - math.cos(t2)**2) < ATOL and
             abs(p1_s0 - math.sin(t2)**2) < ATOL)
    results.append(ok_s0)
    _ok(ok_s0, f"S=∅: P(x₂=0)={p0_s0:.6f}≈{math.cos(t2)**2:.6f}, "
               f"P(x₂=1)={p1_s0:.6f}≈{math.sin(t2)**2:.6f}")

    # Qubit 2, S={1}: sin entrelazamiento θ₂({1}) no existe → misma prob
    p0_s1, p1_s1 = prob_conditional(nf, 2, frozenset({1}))
    ok_s1 = (abs(p0_s1 - math.cos(t2)**2) < ATOL and
             abs(p1_s1 - math.sin(t2)**2) < ATOL)
    results.append(ok_s1)
    _ok(ok_s1, f"S={{1}}: igual a S=∅ (sin ent_amp)")

    return all(results)


# ─────────────────────────────────────────────────────────────────────────────
# M-5: prob_conditional — Bell state, sectores activos
# ─────────────────────────────────────────────────────────────────────────────

def test_m5_conditional_bell():
    print("\n=== M-5: prob_conditional — Bell (sectores) ===")
    nf = make_bell_nf()
    results = []

    # P(x₂=0 | S=∅)  = 1.0
    p0, p1 = prob_conditional(nf, 2, frozenset())
    ok = abs(p0 - 1.0) < ATOL and abs(p1) < ATOL
    results.append(ok)
    _ok(ok, f"P(x₂=0|S=∅)={p0:.6f}≈1, P(x₂=1|S=∅)={p1:.6f}≈0")

    # P(x₂=1 | S={1}) = 1.0
    p0, p1 = prob_conditional(nf, 2, frozenset({1}))
    ok = abs(p1 - 1.0) < ATOL and abs(p0) < ATOL
    results.append(ok)
    _ok(ok, f"P(x₂=0|S={{1}})={p0:.6f}≈0, P(x₂=1|S={{1}})={p1:.6f}≈1")

    return all(results)


# ─────────────────────────────────────────────────────────────────────────────
# M-6: probs() — distribución completa Bell NF
# ─────────────────────────────────────────────────────────────────────────────

def test_m6_probs_bell():
    print("\n=== M-6: probs() — distribución completa Bell ===")
    nf = make_bell_nf()
    d = probs(nf)

    p00 = d.get((0, 0), 0.0)
    p11 = d.get((1, 1), 0.0)
    p01 = d.get((0, 1), 0.0)
    p10 = d.get((1, 0), 0.0)

    ok_00 = abs(p00 - 0.5) < ATOL
    ok_11 = abs(p11 - 0.5) < ATOL
    ok_01 = p01 < ATOL
    ok_10 = p10 < ATOL
    ok_sum = abs(sum(d.values()) - 1.0) < ATOL

    results = [ok_00, ok_11, ok_01, ok_10, ok_sum]
    print(f"  P(00)={p00:.6f}, P(11)={p11:.6f}, P(01)={p01:.2e}, P(10)={p10:.2e}")
    _ok(all(results), f"Suma={sum(d.values()):.8f}, estados:{sorted(d.keys())}")
    return all(results)


# ─────────────────────────────────────────────────────────────────────────────
# M-7: probs() — distribución completa GHZ 3Q
# ─────────────────────────────────────────────────────────────────────────────

def test_m7_probs_ghz():
    print("\n=== M-7: probs() — distribución completa GHZ 3Q ===")
    nf = make_ghz_nf()
    d = probs(nf)

    p000 = d.get((0, 0, 0), 0.0)
    p111 = d.get((1, 1, 1), 0.0)
    rest = sum(v for k, v in d.items() if k not in ((0, 0, 0), (1, 1, 1)))

    ok_000 = abs(p000 - 0.5) < ATOL
    ok_111 = abs(p111 - 0.5) < ATOL
    ok_rest = rest < ATOL
    ok_sum = abs(sum(d.values()) - 1.0) < ATOL

    results = [ok_000, ok_111, ok_rest, ok_sum]
    print(f"  P(000)={p000:.6f}, P(111)={p111:.6f}, resto={rest:.2e}, suma={sum(d.values()):.8f}")
    _ok(all(results), f"estados con p>0: {sorted(d.keys())}")
    return all(results)


# ─────────────────────────────────────────────────────────────────────────────
# M-8: probs() suman 1 — estados de producto aleatorios
# ─────────────────────────────────────────────────────────────────────────────

def test_m8_probs_sum_to_one():
    print("\n=== M-8: probs() suma = 1 para estados de producto aleatorios ===")
    rng = np.random.default_rng(42)
    results = []
    for N in range(1, 6):
        thetas = rng.uniform(0, np.pi / 2, N).tolist()
        nf = make_product(thetas)
        d = probs(nf)
        s = sum(d.values())
        ok = abs(s - 1.0) < ATOL
        results.append(ok)
        if not ok:
            print(f"    N={N}: suma={s:.10f}")
    ok_all = all(results)
    _ok(ok_all, f"{sum(results)}/{len(results)} estados de producto OK")
    return ok_all


# ─────────────────────────────────────────────────────────────────────────────
# M-9: marginal_prob consistente con probs()
# ─────────────────────────────────────────────────────────────────────────────

def test_m9_marginal_vs_probs():
    """
    Para cada qubit i, marginal_prob debe coincidir con la suma marginal
    calculada a partir de probs().
    """
    print("\n=== M-9: marginal_prob consistente con probs() ===")
    results = []

    # Bell
    nf_bell = make_bell_nf()
    d_bell = probs(nf_bell)
    for i in range(1, nf_bell.N + 1):
        p1_from_probs = sum(v for bits, v in d_bell.items() if bits[i - 1] == 1)
        _, p1_marginal = marginal_prob(nf_bell, i)
        ok = abs(p1_from_probs - p1_marginal) < ATOL
        results.append(ok)
        if not ok:
            print(f"  Bell qubit {i}: probs={p1_from_probs:.6f} marginal={p1_marginal:.6f}")

    # GHZ
    nf_ghz = make_ghz_nf()
    d_ghz = probs(nf_ghz)
    for i in range(1, nf_ghz.N + 1):
        p1_from_probs = sum(v for bits, v in d_ghz.items() if bits[i - 1] == 1)
        _, p1_marginal = marginal_prob(nf_ghz, i)
        ok = abs(p1_from_probs - p1_marginal) < ATOL
        results.append(ok)
        if not ok:
            print(f"  GHZ qubit {i}: probs={p1_from_probs:.6f} marginal={p1_marginal:.6f}")

    # Estado producto 4Q arbitrario
    thetas = [np.pi / 7, np.pi / 5, np.pi / 3, np.pi / 8]
    nf_prod = make_product(thetas)
    d_prod = probs(nf_prod)
    for i in range(1, 5):
        p1_from_probs = sum(v for bits, v in d_prod.items() if bits[i - 1] == 1)
        _, p1_marginal = marginal_prob(nf_prod, i)
        ok = abs(p1_from_probs - p1_marginal) < ATOL
        results.append(ok)
        if not ok:
            print(f"  Prod qubit {i}: probs={p1_from_probs:.6f} marginal={p1_marginal:.6f}")

    ok_all = all(results)
    _ok(ok_all, f"{sum(results)}/{len(results)} qubits OK")
    return ok_all


# ─────────────────────────────────────────────────────────────────────────────
# M-10: p0 + p1 = 1 para prob_conditional en todos los sectores
# ─────────────────────────────────────────────────────────────────────────────

def test_m10_prob_sum_one():
    print("\n=== M-10: p0 + p1 = 1 para prob_conditional ===")
    results = []

    for nf, label in [(make_bell_nf(), "Bell"), (make_ghz_nf(), "GHZ")]:
        for i in range(1, nf.N + 1):
            # Enumerar todos los sectores posibles para el qubit i
            prev = list(range(1, i))
            for r in range(len(prev) + 1):
                for subset in combinations(prev, r):
                    S = frozenset(subset)
                    p0, p1 = prob_conditional(nf, i, S)
                    s = p0 + p1
                    ok = abs(s - 1.0) < ATOL
                    results.append(ok)
                    if not ok:
                        print(f"  {label} q{i} S={S}: p0+p1={s:.10f}")

    ok_all = all(results)
    _ok(ok_all, f"{sum(results)}/{len(results)} sectores: p0+p1=1")
    return ok_all


# ─────────────────────────────────────────────────────────────────────────────
# M-11: sample — reproducibilidad con seed
# ─────────────────────────────────────────────────────────────────────────────

def test_m11_sample_seed():
    print("\n=== M-11: sample — reproducibilidad con seed ===")
    nf = make_bell_nf()
    shots = 20
    seed = 2024

    r1 = sample(nf, shots=shots, seed=seed)
    r2 = sample(nf, shots=shots, seed=seed)
    ok = r1 == r2
    _ok(ok, f"Dos llamadas con seed={seed}: {'idénticas' if ok else 'DIFERENTES'}")
    if not ok:
        print(f"  r1={r1[:5]}...")
        print(f"  r2={r2[:5]}...")
    return ok


# ─────────────────────────────────────────────────────────────────────────────
# M-12: sample — distribución estadística Bell
# ─────────────────────────────────────────────────────────────────────────────

def test_m12_sample_distribution_bell():
    """
    Con suficientes muestras, la distribución de sample debe converger a la
    distribución teórica del estado Bell.  Umbral: |freq - p_th| < 3σ.
    """
    print(f"\n=== M-12: sample distribución Bell ({STAT_SHOTS} shots) ===")
    nf = make_bell_nf()
    results_list = sample(nf, shots=STAT_SHOTS, seed=0)

    counts: dict = {}
    for bits in results_list:
        counts[bits] = counts.get(bits, 0) + 1

    expected = {(0, 0): 0.5, (1, 1): 0.5}
    ok = True
    for outcome, p_th in expected.items():
        freq = counts.get(outcome, 0) / STAT_SHOTS
        sigma = math.sqrt(p_th * (1 - p_th) / STAT_SHOTS)
        ok_i = abs(freq - p_th) < 4 * sigma      # 4σ: p_fail ≈ 3e-5
        ok = ok and ok_i
        print(f"  P({outcome})={p_th:.4f}  freq={freq:.4f}  |Δ|/σ={(abs(freq-p_th)/sigma):.2f}")

    # Verificar que no aparecen estados imposibles
    unexpected = [k for k in counts if k not in expected]
    ok_unexp = len(unexpected) == 0
    if not ok_unexp:
        print(f"  FALLO: estados inesperados: {unexpected}")
    ok = ok and ok_unexp
    _ok(ok, "distribución estadística")
    return ok


# ─────────────────────────────────────────────────────────────────────────────
# M-13: sample n_qubits — Measure-First
# ─────────────────────────────────────────────────────────────────────────────

def test_m13_sample_measure_first():
    """
    Técnica Measure-First: sample(nf, n_qubits=k) mide solo los primeros k qubits.
    La distribución marginal de esos k qubits debe coincidir con probs() marginal.
    """
    print("\n=== M-13: sample n_qubits (Measure-First) ===")
    # Usamos GHZ: si solo medimos qubit 1, debemos obtener P(0)≈P(1)≈0.5
    # Si medimos qubits 1 y 2, nunca vemos (0,1) ni (1,0)
    nf = make_ghz_nf()
    results = []

    # k=1: distribución marginal de x₁
    r_k1 = sample(nf, shots=STAT_SHOTS, seed=1, n_qubits=1)
    assert all(len(b) == 1 for b in r_k1), "n_qubits=1 debe dar tuplas de longitud 1"
    freq_0 = sum(1 for b in r_k1 if b[0] == 0) / STAT_SHOTS
    freq_1 = sum(1 for b in r_k1 if b[0] == 1) / STAT_SHOTS
    ok_k1 = abs(freq_0 - 0.5) < 0.02 and abs(freq_1 - 0.5) < 0.02
    results.append(ok_k1)
    print(f"  k=1: P(x₁=0)={freq_0:.4f} P(x₁=1)={freq_1:.4f}  "
          f"[{'OK' if ok_k1 else 'FALLO'}]")

    # k=2: solo (0,0) y (1,1) deben aparecer
    r_k2 = sample(nf, shots=STAT_SHOTS, seed=2, n_qubits=2)
    assert all(len(b) == 2 for b in r_k2), "n_qubits=2 debe dar tuplas de longitud 2"
    unexpected_k2 = [b for b in set(r_k2) if b not in ((0, 0), (1, 1))]
    ok_k2 = len(unexpected_k2) == 0
    results.append(ok_k2)
    print(f"  k=2: estados={sorted(set(r_k2))} "
          f"[{'OK' if ok_k2 else 'FALLO (estados inesperados)'}]")

    # k=3: debe coincidir con sample(nf, ...) completo
    r_k3 = sample(nf, shots=100, seed=3, n_qubits=3)
    r_full = sample(nf, shots=100, seed=3)
    ok_k3 = r_k3 == r_full
    results.append(ok_k3)
    print(f"  k=3 == n_qubits completo: [{'OK' if ok_k3 else 'FALLO'}]")

    # Verificar que k > N lanza ValueError
    try:
        sample(nf, shots=1, n_qubits=nf.N + 1)
        ok_err = False
    except ValueError:
        ok_err = True
    results.append(ok_err)
    print(f"  n_qubits>N lanza ValueError: [{'OK' if ok_err else 'FALLO'}]")

    ok_all = all(results)
    _ok(ok_all, f"{sum(results)}/{len(results)} subtests Measure-First OK")
    return ok_all


# ─────────────────────────────────────────────────────────────────────────────
# M-14: sample Bell via Circuit — coincide con distribución teórica
# ─────────────────────────────────────────────────────────────────────────────

def test_m14_sample_vs_circuit():
    """
    Construye Bell via Circuit, extrae NormalFormData._data, y verifica que
    probs() coincide con la distribución teórica.
    """
    print("\n=== M-14: probs() Bell via Circuit ===")
    c = Circuit(2)
    c.add(H(1))
    c.add(CNOT(1, 2))
    psi = c.run()
    nf = psi._data   # NormalFormData interno

    d = probs(nf)
    p00 = d.get((0, 0), 0.0)
    p11 = d.get((1, 1), 0.0)
    rest = sum(v for k, v in d.items() if k not in ((0, 0), (1, 1)))

    ok_00 = abs(p00 - 0.5) < ATOL
    ok_11 = abs(p11 - 0.5) < ATOL
    ok_rest = rest < ATOL

    results = [ok_00, ok_11, ok_rest]
    print(f"  P(00)={p00:.6f} P(11)={p11:.6f} resto={rest:.2e}")
    # Comparar también con probabilities() del Circuit
    circuit_probs = psi.probabilities()
    p00_c = circuit_probs.get("00", 0.0)
    p11_c = circuit_probs.get("11", 0.0)
    ok_vs_circuit = abs(p00 - p00_c) < ATOL and abs(p11 - p11_c) < ATOL
    results.append(ok_vs_circuit)
    print(f"  measure.probs vs circuit.probabilities(): "
          f"Δ(00)={abs(p00-p00_c):.2e} Δ(11)={abs(p11-p11_c):.2e}")

    ok_all = all(results)
    _ok(ok_all, "Bell via Circuit")
    return ok_all


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        ("M-1  prob_qubit1 |0⟩",             test_m1_prob_qubit1_zero),
        ("M-2  prob_qubit1 |+⟩",             test_m2_prob_qubit1_plus),
        ("M-3  qubit1 == conditional(∅)",     test_m3_qubit1_vs_conditional),
        ("M-4  conditional producto 2Q",      test_m4_conditional_product),
        ("M-5  conditional Bell sectores",    test_m5_conditional_bell),
        ("M-6  probs() Bell",                 test_m6_probs_bell),
        ("M-7  probs() GHZ 3Q",              test_m7_probs_ghz),
        ("M-8  probs() suma=1 producto",      test_m8_probs_sum_to_one),
        ("M-9  marginal_prob vs probs()",     test_m9_marginal_vs_probs),
        ("M-10 p0+p1=1 todos sectores",       test_m10_prob_sum_one),
        ("M-11 sample seed reproducible",     test_m11_sample_seed),
        ("M-12 sample distribución Bell",     test_m12_sample_distribution_bell),
        ("M-13 sample Measure-First",         test_m13_sample_measure_first),
        ("M-14 probs() Bell via Circuit",     test_m14_sample_vs_circuit),
    ]

    print("=" * 62)
    print("  Spheric QSimov — Medidas (measure.py)")
    print("=" * 62)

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

    print("\n" + "=" * 62)
    print("  RESUMEN")
    print("=" * 62)
    all_ok = True
    for name, ok in summary:
        mark = "✓" if ok else "✗"
        print(f"  {mark}  {name}")
        all_ok = all_ok and ok
    n_ok = sum(1 for _, ok in summary if ok)
    print("=" * 62)
    print(f"  {n_ok}/{len(summary)} tests OK  {'— TODOS OK' if all_ok else '— HAY FALLOS'}")
    print("=" * 62)
    sys.exit(0 if all_ok else 1)
