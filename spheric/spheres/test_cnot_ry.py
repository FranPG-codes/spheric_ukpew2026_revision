"""
test_cnot_ry.py — Como test_cnot_aleatorio.py, pero tras las CNOT se aplica una
rotación RY de ángulo aleatorio a cada qubit (una por qubit).

Para cada semilla:
  1. Registro de N = 20 qubits con esferas aleatorias (θ, φ), igual que en
     test_cnot_aleatorio: doki recibe el producto tensorial; Spheric, las
     esferas.
  2. 20 CNOT entre pares al azar, alternando hacia delante y hacia atrás.
  3. RY(α_k) sobre cada qubit k = 0 … N−1, con α_k ∈ (−π, π] al azar.
  4. Comprobaciones, para Spheric B (por defecto) y A (SPHERIC_SWAP_H=1).
     Criterio: vectores de estado iguales a 10⁻⁶; esferas iguales comparando
     θ y φ ponderados por la amplitud del sector (|Δθ|·√P(S) ≤ 10⁻⁶,
     |Δφ|·sin θ·√P(S) ≤ 10⁻⁵) y σ idéntico; los máximos sin ponderar se
     informan pero no deciden, porque en sectores casi improbables están
     dominados por el redondeo de la codificación y, para φ, por el gauge:
     a) A frente a B: ahora pueden seguir caminos distintos (RY no es nativa:
        B rehace el sufijo o el bloque; A mueve el qubit al final de su
        componente), así que se exige que coincidan salvo precisión, esfera
        a esfera y sector a sector, y que den el mismo vector de estado;
     b) el vector de doki convertido a esferas coincide con Spheric;
     c) Spheric convertido a vector coincide con doki (con fase global).

Ejecutar:  python -m spheres.test_cnot_ry [semillas] [N] [CNOT]
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np

import doki
from spheres import qsimov_core as sdoki, _swap
from spheres.test_cnot_aleatorio import (X, TOL_AMP, random_spheres, product_vector,
                                         spheric_from_spheres, cnot_sequence, spheres_match, fmt_match)


# φ admite más margen que θ.  θ depende solo de probabilidades, pero φ depende
# del «gauge»: en cada sector la fase de la rama |0⟩ se pasa a los qubits
# anteriores, y en los sectores donde cos θ ≈ 0 esa fase está mal condicionada.
# Dos formas normales del mismo estado pueden repartir entonces una fase de
# ~10⁻⁵ rad de forma distinta entre varios qubits sin que cambie ninguna
# amplitud (el vector de estado coincide a 10⁻⁸).
TOL_PHI_GAUGE = 1e-5      # sobre |Δφ|·sin θ·√P(S); el máximo sin ponderar solo se informa


def ry(a):
    c, s = math.cos(a / 2), math.sin(a / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def run(seed, n=20, n_gates=20, verbose=True):
    rng = np.random.default_rng(seed)
    theta, phi = random_spheres(n, rng)
    ops = cnot_sequence(n, n_gates, rng)
    alphas = rng.uniform(-math.pi, math.pi, n)

    t0 = time.perf_counter()
    rd = doki.registry_new_data(n, list(product_vector(theta, phi)), False)
    gx = doki.gate_new(1, X.tolist(), False)
    for c, t in ops:
        rd = doki.registry_apply(rd, gx, [t], {c}, set(), -1, False)
    for k in range(n):
        rd = doki.registry_apply(rd, doki.gate_new(1, ry(alphas[k]).tolist(), False), [k], set(), set(), -1, False)
    v_doki = np.array([doki.registry_get(rd, i, False, False) for i in range(1 << n)])
    t_doki = time.perf_counter() - t0

    out = {}
    for name, h in (("B", False), ("A", True)):
        _swap.ENABLED_H = h
        sdoki.reset_stats()
        t0 = time.perf_counter()
        r = spheric_from_spheres(theta, phi)
        for c, t in ops:
            r = sdoki.registry_apply(r, X, [t], {c}, set(), -1, False)
        t_cnot = time.perf_counter() - t0
        for k in range(n):
            r = sdoki.registry_apply(r, ry(alphas[k]), [k], set(), set(), -1, False)
        out[name] = dict(reg=r, t=time.perf_counter() - t0, t_cnot=t_cnot, st=dict(sdoki.STATS))
    _swap.ENABLED_H = False

    ok = True
    msgs = []
    # a) A frente a B (κ de la forma normal extraída de doki)
    rA, rB = out["A"]["reg"], out["B"]["reg"]
    v_A, v_B = rA.statevector(), rB.statevector()
    t0 = time.perf_counter()
    r_ext = sdoki.registry_new_data(n, v_doki)
    t_ext = time.perf_counter() - t0
    G = len(ops) + n
    t0 = time.perf_counter()
    m_ab = spheres_match(rA, rB, 2 * G, ref=r_ext)    # dos cálculos de G puertas: se suman sus errores
    t_chk = time.perf_counter() - t0
    err_ab = float(np.max(np.abs(v_A - v_B)))
    ok_ab = m_ab["ok"] and err_ab < TOL_AMP
    ok &= ok_ab
    msgs.append(f"A vs B: {fmt_match(m_ab)}; vector {err_ab:.0e}")
    # b) y c), para B y para A
    for name in ("B", "A"):
        r = out[name]["reg"]
        mt = spheres_match(r_ext, r, G)
        err_v = float(np.max(np.abs((v_B if name == "B" else v_A) - v_doki)))
        ok_v = err_v < TOL_AMP
        ok &= mt["ok"] and ok_v
        msgs.append(f"{name}: doki→esferas {fmt_match(mt)}; vector {err_v:.0e} → {'OK' if ok_v else 'FALLO'}")
    nB = rB.nf
    n_ent = len(nB.ent_amp) + len(nB.ent_phase) + len(nB.sector_sign)
    sB, sA = out["B"]["st"], out["A"]["st"]
    if verbose:
        print(f"semilla {seed}: " + " | ".join(msgs) +
              f" | entradas {n_ent} | RY en B: sufijo {sB['sufijo']}, bloque {sB['bloque']}"
              f" (máx {sB['bloque_max']}); en A: intercambio {sA['intercambio'] - 10}, sufijo {sA['sufijo']},"
              f" bloque {sA['bloque']} (máx {sA['bloque_max']}) | t doki {t_doki:.2f} s, B {out['B']['t']:.2f} s"
              f" (CNOT {out['B']['t_cnot']:.2f}), A {out['A']['t']:.2f} s (CNOT {out['A']['t_cnot']:.2f}),"
              f" extracción {t_ext:.1f} s, comprobación de esferas {t_chk:.2f} s", flush=True)
    return ok


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    g = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    print(f"N = {n}, {g} CNOT alternando delante/atrás + RY aleatoria en cada qubit, {seeds} semillas, "
          f"orden {sdoki.QUBIT_ORDER}", flush=True)
    res = []
    for s in range(seeds):
        try:
            res.append(run(s, n, g))
        except MemoryError as e:
            print(f"semilla {s}: inviable ({e})", flush=True)
    print(f"TOTAL: {sum(res)}/{len(res)} semillas correctas ({seeds - len(res)} inviables)", flush=True)
    return all(res)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
