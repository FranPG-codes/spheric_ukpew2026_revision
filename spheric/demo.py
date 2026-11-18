"""
demo.py — Ejemplos de uso del simulador de esferas: puertas y medidas.

Ejecutar desde la carpeta que contiene el paquete `spheres/`:

    python demo.py

Ejemplos
--------
1. Puertas básicas: superposición, fases y estado de Bell
2. Medida con colapso sobre un estado de Bell
3. Estado GHZ: medir un qubit colapsa todo el sistema
4. La medida destruye la interferencia (H·H frente a H·medida·H)
5. Teleportación con medida a mitad de circuito y correcciones clásicas
6. Post-selección y estimación de probabilidades por repetición
7. sample() frente a measure(): muestrear no altera el estado

Convenciones
------------
· Qubits 1-indexados; q1 es el bit más significativo del índice del vector.
· Rz(φ) = diag(1, e^{iφ}).
· psi.measure(q) devuelve (bit, estado_colapsado, probabilidad) y no modifica
  psi: el estado colapsado es un objeto nuevo.
"""

import sys
import numpy as np

sys.path.insert(0, ".")

from spheres import Circuit, NormalForm
from spheres import gates as g
from spheres import measure as m

np.set_printoptions(precision=4, suppress=True)
RNG = np.random.default_rng(2026)      # una única fuente de aleatoriedad


def titulo(texto):
    print("\n" + "═" * 72)
    print(texto)
    print("═" * 72)


def ket(psi, tol=1e-9):
    """Representación legible del estado: suma de amplitudes no nulas."""
    v = psi.to_statevector(canonical=True)
    N = psi.N
    partes = []
    for x, a in enumerate(v):
        if abs(a) < tol:
            continue
        if abs(a.imag) < tol:
            coef = f"{a.real:+.4f}"
        else:
            coef = f"({a.real:+.4f}{a.imag:+.4f}j)"
        partes.append(f"{coef}|{x:0{N}b}⟩")
    return "  ".join(partes)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Puertas básicas
# ─────────────────────────────────────────────────────────────────────────────

titulo("1. Puertas básicas: superposición, fases y estado de Bell")

c = Circuit(1)
c.add(g.H(1))
print("H|0⟩         =", ket(c.run()))

c.add(g.T(1))
print("T·H|0⟩       =", ket(c.run()))

c = Circuit(1)
c.add_many(g.X(1), g.H(1))
print("H·X|0⟩ = |−⟩ =", ket(c.run()))

bell = Circuit(2)
bell.add_many(g.H(1), g.CNOT(1, 2))
psi_bell = bell.run()
print("\nCircuito de Bell:")
print(bell.draw())
print("|Φ⁺⟩         =", ket(psi_bell))
print("Probabilidades:", {k: round(v, 4) for k, v in psi_bell.probabilities().items() if v > 1e-9})
print("Componentes entrelazadas:", psi_bell.entanglement_components())

# CNOT en ambos sentidos: el control puede ir antes o después del target
print("\nCNOT con control posterior al target:")
for x in ("01", "11"):
    c = Circuit(2)
    if x[0] == "1":
        c.add(g.X(1))
    c.add_many(g.X(2), g.CNOT(2, 1))         # control q2 → target q1
    print(f"  CNOT(q2→q1)|{x}⟩ =", ket(c.run()))

bell_inv = Circuit(2)
bell_inv.add_many(g.H(2), g.CNOT(2, 1))      # Bell preparado «al revés»
print("  H(q2), CNOT(q2→q1):", ket(bell_inv.run()))


# ─────────────────────────────────────────────────────────────────────────────
# 2. Medida con colapso sobre un estado de Bell
# ─────────────────────────────────────────────────────────────────────────────

titulo("2. Medida con colapso sobre |Φ⁺⟩")

bit1, post, p = psi_bell.measure(1, rng=RNG)
print(f"Medir q1 → {bit1}   (probabilidad {p:.2f})")
print("Estado tras el colapso:", ket(post))
print("Componentes entrelazadas tras medir:", post.entanglement_components())

bit2, _, p2 = post.measure(2, rng=RNG)
print(f"Medir q2 → {bit2}   (probabilidad {p2:.2f}: ya está determinado)")

print("\nDiez repeticiones independientes (q1, q2):")
pares = []
for _ in range(10):
    b1, s, _ = psi_bell.measure(1, rng=RNG)
    b2, s, _ = s.measure(2, rng=RNG)
    pares.append(f"{b1}{b2}")
print("  ", " ".join(pares), " ← siempre 00 ó 11")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Estado GHZ
# ─────────────────────────────────────────────────────────────────────────────

titulo("3. GHZ de 4 qubits: medir un qubit colapsa todo el sistema")

ghz = Circuit(4)
ghz.add(g.H(1))
for k in range(1, 4):
    ghz.add(g.CNOT(k, k + 1))
psi_ghz = ghz.run()
print("|GHZ⟩ =", ket(psi_ghz))

b, post, p = psi_ghz.measure(3, rng=RNG)
print(f"\nMedir q3 → {b}  (p = {p:.2f})")
print("Estado colapsado =", ket(post))
print("Resultados de medir después q1, q2, q4:",
      [post.measure(q, rng=RNG)[0] for q in (1, 2, 4)])


# ─────────────────────────────────────────────────────────────────────────────
# 4. La medida destruye la interferencia
# ─────────────────────────────────────────────────────────────────────────────

titulo("4. La medida destruye la interferencia")

hh = Circuit(1)
hh.add_many(g.H(1), g.H(1))
print("H·H|0⟩ =", ket(hh.run()), " → medir da siempre 0")

shots = 2000
h1 = Circuit(1); h1.add(g.H(1))
unos_sin = sum(hh.run().measure(1, rng=RNG)[0] for _ in range(shots))
unos_con = 0
for _ in range(shots):
    _, s, _ = h1.run().measure(1, rng=RNG)   # medida intermedia
    s = h1.run(initial=s)                    # segunda H sobre el estado colapsado
    unos_con += s.measure(1, rng=RNG)[0]
print(f"Sin medida intermedia: P(1) ≈ {unos_sin / shots:.3f}   (teórico 0)")
print(f"Con medida intermedia: P(1) ≈ {unos_con / shots:.3f}   (teórico 0.5)")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Teleportación con medida real
# ─────────────────────────────────────────────────────────────────────────────

titulo("5. Teleportación: medida a mitad de circuito y correcciones clásicas")


def teleportar(alpha, phi, rng):
    """
    Teleporta  |ψ⟩ = cos(α/2)|0⟩ + e^{iφ} sin(α/2)|1⟩  de q1 a q3.
    Devuelve (m1, m2, fidelidad del estado recibido en q3).
    """
    c = Circuit(3)
    c.add_many(g.Ry(1, alpha), g.Rz(1, phi))     # estado a enviar
    c.add_many(g.H(2), g.CNOT(2, 3))             # par de Bell q2–q3
    c.add_many(g.CNOT(1, 2), g.H(1))             # medida de Bell (parte unitaria)
    psi = c.run()

    m1, psi, _ = psi.measure(1, rng=rng)         # medidas reales
    m2, psi, _ = psi.measure(2, rng=rng)

    corr = Circuit(3)                            # correcciones clásicas
    if m2:
        corr.add(g.X(3))
    if m1:
        corr.add(g.Z(3))
    psi = corr.run(initial=psi)

    # q1 y q2 están en |m1 m2⟩: el estado de q3 son dos amplitudes
    v = psi.to_statevector()
    base = (m1 << 2) | (m2 << 1)
    recibido = np.array([v[base], v[base | 1]])
    esperado = np.array([np.cos(alpha / 2), np.exp(1j * phi) * np.sin(alpha / 2)])
    fid = abs(np.vdot(esperado, recibido)) ** 2
    return m1, m2, fid


print(f"{'α':>7} {'φ':>7}   m1 m2   fidelidad")
fids = []
for _ in range(8):
    a, f = RNG.uniform(0, 2 * np.pi, 2)
    m1, m2, fid = teleportar(a, f, RNG)
    fids.append(fid)
    print(f"{a:7.3f} {f:7.3f}    {m1}  {m2}    {fid:.10f}")
print(f"Fidelidad mínima: {min(fids):.10f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Post-selección y estimación de probabilidades
# ─────────────────────────────────────────────────────────────────────────────

titulo("6. Post-selección y estimación de probabilidades")

c = Circuit(3)
c.add_many(g.Ry(1, 1.1), g.CRy(1, 2, 2.0), g.H(3), g.CNOT(2, 3), g.T(3))
psi = c.run()
print("Estado:", ket(psi))

for b in (0, 1):
    _, post, p = psi.measure(2, outcome=b)
    print(f"\nPost-selección q2 = {b}  (P = {p:.4f})")
    print("  estado:", ket(post))

p0, p1 = m.marginal_prob(psi._data_raw, 2)
shots = 4000
freq = sum(psi.measure(2, rng=RNG)[0] for _ in range(shots)) / shots
print(f"\nP(q2=1) exacta = {p1:.4f}   estimada con {shots} medidas = {freq:.4f}")

try:
    NormalForm.zero(2).measure(1, outcome=1)
except ValueError as e:
    print("Forzar un resultado imposible lanza ValueError:", e)


# ─────────────────────────────────────────────────────────────────────────────
# 7. sample() frente a measure()
# ─────────────────────────────────────────────────────────────────────────────

titulo("7. sample() frente a measure()")

print("sample() extrae resultados de la distribución SIN modificar el estado;")
print("measure() simula una medida física y devuelve el estado colapsado.\n")
print("counts(|Φ⁺⟩, 1000) =", m.counts(psi_bell, shots=1000, seed=3))
print("|Φ⁺⟩ sigue intacto:", ket(psi_bell))
b, colapsado, _ = psi_bell.measure(1, rng=RNG)
print(f"Tras measure(1) → {b}:", ket(colapsado))
print("counts(colapsado, 1000) =", m.counts(colapsado, shots=1000, seed=3))
