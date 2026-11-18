"""
spheres/_native.py
==================

Puertas aplicadas directamente sobre la forma normal, sin construir el vector
de estado de ningún bloque.

Idea
----
Para cada qubit i, la forma normal guarda tres funciones de los qubits
anteriores S = {j < i : xⱼ = 1}, escritas como polinomios multilineales en la
base de Möbius (una entrada por monomio x_R = ∏_{r∈R} x_r):

    θᵢ(S) = Σ_R a_R x_R          amp[i] (R = ∅) + ent_amp[(R, i)]
    φᵢ(S) = Σ_R b_R x_R          phase[i]       + ent_phase[(R, i)]
    σᵢ(S) = (−1)^{⊕_R c_R x_R}   sector_sign[(R, i)]  (c_R ∈ {0,1}, XOR)

con  fᵢ(xᵢ|S) = σᵢ(S)·cos θᵢ(S) |0⟩ + e^{iφᵢ(S)}·sin θᵢ(S) |1⟩.

Dos familias de puertas se traducen en operaciones algebraicas exactas sobre
esos polinomios, con coste proporcional al número de entradas afectadas:

1. Puertas DIAGONALES (Z, S, T, P, RZ, CZ, CP, CRZ, ZZ, …), con cualquier
   número de targets, controles y anticontroles.  Multiplican cada amplitud
   por e^{iΦ(x)}, y Φ(x) = Σ_j φ_j·[targets = j]·[controles = 1]·[anticontroles = 0]
   se desarrolla en monomios x_U.  Un monomio x_U con m = max(U) es una fase
   sobre la rama |1⟩ del qubit m en los sectores que contienen U∖{m}:
   se suma a ent_phase[(U∖{m}, m)]  (a phase[m] si U = {m}; a la fase global
   si U = ∅).

2. X controlada por un monomio x_K con todos los controles ANTERIORES al
   target t (X, CNOT, Toffoli, …), y también cualquier matriz «antidiagonal»
   [[0, a], [b, 0]] (Y, …) = X · diag(b, a).
   · En el qubit t, en los sectores con x_K = 1 la puerta intercambia las
     ramas:  σc|0⟩ + e^{iφ}s|1⟩  →  e^{iφ}·( s|0⟩ + σe^{−iφ}c|1⟩ ), es decir
         θ' = π/2 − θ,   φ' = −φ + π·[σ = −1],   σ' = +1,
     y la fase común e^{iφ(S)}·x_K pasa a los qubits anteriores como monomios.
     Como funciones:  θ' = θ + x_K(π/2 − 2θ),  φ' = φ + x_K(−2φ + π·c),
     c' = c ⊕ x_K·c.
   · En los qubits j > t, el valor de x_t cambia:  x_t → x_t ⊕ x_K
     = x_t + x_K − 2·x_t·x_K  (para θ y φ, aritmética módulo 2π) y
     x_t → x_t ⊕ x_K (para σ, aritmética módulo 2).  Sin controles,
     x_t → 1 − x_t.

Ambas son identidades exactas sobre el cubo booleano: valen para todos los
sectores, también los de probabilidad 0, así que no requieren re-extracción.
La aritmética es entera (int32 circular, módulo 2π), igual que el resto del
motor.

El resto de puertas (H, U, RX, RY, SWAP, X controlada desde un qubit
posterior, …) siguen el camino general: vector de estado del bloque
entrelazado y re-extracción.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from ._codec import SCALE, encode

_PERIOD = 2 * SCALE
_HALF_PI = SCALE // 2          # encode(π/2)
_PI = SCALE                    # π ≡ −π en la representación circular


def _w(n: int) -> int:
    """Envuelve un entero al rango int32 circular [−2^31, 2^31)."""
    return ((int(n) + SCALE) % _PERIOD) - SCALE


# ─── Polinomios por qubit ────────────────────────────────────────────────────

def _poly(d, field: str, i: int) -> dict:
    """{R: coef} del polinomio `field` ('amp' o 'phase') del qubit i."""
    base = d.amp if field == "amp" else d.phase
    dct = d.ent_amp if field == "amp" else d.ent_phase
    p = {}
    if int(base[i - 1]):
        p[frozenset()] = int(base[i - 1])
    for (S, j), v in dct.items():
        if j == i and S:
            p[S] = int(v)
    return p


def _sign_poly(d, i: int) -> set:
    return {S for (S, j) in d.sector_sign if j == i}


def _set_poly(d, field: str, i: int, p: dict) -> None:
    base = d.amp if field == "amp" else d.phase
    dct = d.ent_amp if field == "amp" else d.ent_phase
    for k in [k for k in dct if k[1] == i]:
        del dct[k]
    base[i - 1] = np.int32(_w(p.get(frozenset(), 0)))
    for R, v in p.items():
        v = _w(v)
        if R and v:
            dct[(R, i)] = np.int32(v)


def _set_sign_poly(d, i: int, s: set) -> None:
    for k in [k for k in d.sector_sign if k[1] == i]:
        del d.sector_sign[k]
    for R in s:
        d.sector_sign[(R, i)] = -1


def _acc(p: dict, R, v: int) -> None:
    n = _w(p.get(R, 0) + v)
    if n:
        p[R] = n
    else:
        p.pop(R, None)


def _add_phase_monomial(d, U: frozenset, val: int) -> int:
    """Fase val·x_U.  Devuelve la parte global (U = ∅) para sumarla a gphase."""
    val = _w(val)
    if not val:
        return 0
    if not U:
        return val
    m = max(U)
    R = U - {m}
    if not R:
        d.phase[m - 1] = np.int32(_w(int(d.phase[m - 1]) + val))
    else:
        key = (R, m)
        n = _w(int(d.ent_phase.get(key, 0)) + val)
        if n:
            d.ent_phase[key] = np.int32(n)
        else:
            d.ent_phase.pop(key, None)
    return 0


# ─── 1. Puertas diagonales ───────────────────────────────────────────────────

def apply_diagonal(d, phases: list, targets: list, ones: set, zeros: set):
    """
    Aplica diag(e^{i·phases[j]}) sobre `targets` (qubits de la forma normal;
    el bit k de j corresponde a targets[k]), con controles `ones` (deben valer
    1) y anticontroles `zeros` (deben valer 0).

    Devuelve (forma normal nueva, fase global añadida en radianes).
    """
    acc: dict = {}
    for j, ph in enumerate(phases):
        if abs(ph) < 1e-15:
            continue
        o = set(ones)
        z = set(zeros)
        for k, q in enumerate(targets):
            (o if (j >> k) & 1 else z).add(q)
        if o & z:
            continue                                   # condición imposible
        z = sorted(z)
        for r in range(len(z) + 1):
            for T in combinations(z, r):
                U = frozenset(o) | frozenset(T)
                acc[U] = acc.get(U, 0.0) + (-1) ** r * ph
    out = d.copy()
    g = 0
    for U, ph in acc.items():
        g += _add_phase_monomial(out, U, int(encode(math.remainder(ph, 2 * math.pi))))
    return out, _w(g) * math.pi / SCALE


# ─── 2. X controlada (controles anteriores al target) ────────────────────────

def apply_controlled_x(d, t: int, K: set):
    """
    X sobre el qubit t (forma normal) si todos los qubits de K valen 1.
    Requiere max(K) < t.  Devuelve (forma normal nueva, fase global en radianes).
    """
    K = frozenset(K)
    if K and max(K) >= t:
        raise ValueError("apply_controlled_x requiere controles anteriores al target")
    N = d.N
    out = d.copy()

    A = _poly(d, "amp", t)
    B = _poly(d, "phase", t)
    C = _sign_poly(d, t)

    # Qubit t:  θ' = θ + x_K(π/2 − 2θ),  φ' = φ + x_K(−2φ + π·c),  c' = c ⊕ x_K·c
    A2 = dict(A)
    _acc(A2, K, _HALF_PI)
    for R, a in A.items():
        _acc(A2, R | K, -2 * a)
    B2 = dict(B)
    for R, b in B.items():
        _acc(B2, R | K, -2 * b)
    for R in C:
        _acc(B2, R | K, _PI)
    C2 = set(C)
    for R in C:
        C2 ^= {R | K}
    _set_poly(out, "amp", t, A2)
    _set_poly(out, "phase", t, B2)
    _set_sign_poly(out, t, C2)

    # Fase común e^{iφ(S)}·x_K hacia los qubits anteriores
    g = 0
    for R, b in B.items():
        g += _add_phase_monomial(out, R | K, b)

    # Qubits posteriores: sustitución x_t → x_t ⊕ x_K
    tset = frozenset([t])
    later = {j for (S, j) in list(d.ent_amp) + list(d.ent_phase) + list(d.sector_sign)
             if j > t and t in S}
    for j in later:
        for field in ("amp", "phase"):
            P = _poly(out, field, j)
            if not any(t in R for R in P):
                continue
            P2 = {}
            for R, v in P.items():
                if t not in R:
                    _acc(P2, R, v)
                    continue
                R0 = R - tset
                if K:
                    _acc(P2, R, v)
                    _acc(P2, R0 | K, v)
                    _acc(P2, R0 | K | tset, -2 * v)
                else:
                    _acc(P2, R0, v)
                    _acc(P2, R, -v)
            _set_poly(out, field, j, P2)
        Cj = _sign_poly(out, j)
        if any(t in R for R in Cj):
            C2 = set()
            for R in Cj:
                C2 ^= {R}
                if t in R:
                    R0 = R - tset
                    C2 ^= {R0 | K} if K else {R0}
            _set_sign_poly(out, j, C2)
    return out, _w(g) * math.pi / SCALE
