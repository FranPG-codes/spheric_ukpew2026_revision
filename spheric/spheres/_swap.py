"""
spheres/_swap.py
================

Intercambio de dos qubits contiguos en el orden de la forma normal.

La forma normal es una cadena de condicionales,

    Ψ(x) = f₁(x₁) · f₂(x₂|x₁) · … · f_N(x_N|x₁…x_{N−1}),

así que intercambiar las posiciones i e i+1 solo cambia esos dos factores:
los anteriores no ven a ninguno de los dos y los posteriores dependen de x_i
y x_{i+1} como conjunto de variables (sus monomios solo cambian de nombre).
Para cada sector s de las variables anteriores se reescribe

    a(x, y | s) = f_i(x | s) · f_{i+1}(y | s, x)  =  g(y | s) · h(x | s, y)

(regla de Bayes en dos variables).  La fase común de g en cada sector pasa a
los qubits anteriores como monomios de fase, igual que en el camino por
sufijo.  Coste 4·2^m, con m = |soporte(f_i) ∪ soporte(f_{i+1}) ∖ {i}|.

Usos (qsimov_core):
  · CNOT hacia atrás (control posterior al target): se lleva el target detrás
    de los controles, se aplica la X controlada nativa y se devuelve a su
    posición.  SPHERIC_SWAP=1 (por defecto).
  · Puertas generales sobre un qubit del que dependen otros posteriores: se
    lleva el qubit al final de su componente, donde la puerta es local a su
    factor, y se devuelve.  Es la «opción A»: desactivada por defecto,
    SPHERIC_SWAP_H=1 la activa.  En circuitos Clifford y Clifford + T es
    claramente mejor (igual o más rápida en todos los casos medidos, ×3–×18
    en los densos); en circuitos genéricos densos cuesta un 15–21 % más.
    Ver los experimentos 6–7 y las pruebas A/B en experiments/clifford.

El orden de la forma normal no cambia al terminar la puerta: el registro no
guarda ninguna permutación.  Desactivar ambas variables devuelve exactamente
el comportamiento del experimento 5.
"""

from __future__ import annotations

import math
import os

import numpy as np

from ._codec import SCALE, encode
from ._simplify import _Index, _eval
from ._native import _w

ENABLED = os.environ.get("SPHERIC_SWAP", "1") == "1"
ENABLED_H = os.environ.get("SPHERIC_SWAP_H", "0") == "1"
# Un intercambio con m variables cuesta ~4·2^m; el núcleo permite hasta
# max(MAX_VARS, |Q| − 1), porque la alternativa es un bloque de |Q| qubits.
MAX_VARS = int(os.environ.get("SPHERIC_SWAP_MAX_VARS", "14"))
# Presupuesto: los intercambios de una puerta no pueden costar más que
# BUDGET × el bloque que evitan (|Q|·2^|Q|).  0 = sin presupuesto.
BUDGET = float(os.environ.get("SPHERIC_SWAP_BUDGET", "1"))
_EPS = 1e-12

STATS = {"intercambios": 0, "triviales": 0, "vars_max": 0, "abortados": 0}


class TooBig(Exception):
    """El soporte supera MAX_VARS: se deja la puerta al camino general."""


def _dec(a):
    return np.asarray(a, dtype=np.float64) * (math.pi / SCALE)


def _moebius_float(a, nbits):
    a = np.array(a, dtype=np.float64)
    for k in range(nbits):
        st = 1 << k
        t = a.reshape(-1, st << 1)
        t[:, st:] -= t[:, :st]
    return a


def _to_poly(coef, vars_sorted):
    """Coeficientes de Möbius (float, rad) → {R: int32 codificado}."""
    m = len(vars_sorted)
    out = {}
    for p in np.nonzero(np.abs(coef) > _EPS)[0]:
        v = int(encode(math.remainder(float(coef[p]), 2 * math.pi)))
        if v:
            R = frozenset(vars_sorted[k] for k in range(m) if (p >> (m - 1 - k)) & 1)
            out[R] = v
    return out


def _to_poly_vals(vals, vars_sorted):
    """Valores por sector (rad) → {R: coeficiente codificado}.  Con
    INT_MOEBIUS los valores se codifican antes de la transformada (en
    enteros), y cada sector conserva su valor con error ≤ ½ unidad."""
    from ._engine import INT_MOEBIUS, _encode_values, _moebius_int
    m = len(vars_sorted)
    if not INT_MOEBIUS:
        return _to_poly(_moebius_float(vals, m), vars_sorted)
    coef = _moebius_int(_encode_values(vals), m)
    out = {}
    for p in np.nonzero(coef)[0]:
        R = frozenset(vars_sorted[k] for k in range(m) if (p >> (m - 1 - k)) & 1)
        out[R] = int(coef[p])
    return out


def _amps(th, ph, sg):
    """Amplitudes (rama 0, rama 1) de un factor con θ, φ (float) y σ (0/1)."""
    s = np.where(sg.astype(bool), -1.0, 1.0)
    return s * np.cos(th), np.exp(1j * ph) * np.sin(th)


FLOAT_MOVES = os.environ.get("SPHERIC_SWAP_FLOAT", "1") == "1"
_DROP = 1e-12            # rad: coeficientes en coma flotante menores se descartan (≪ 1 unidad)
_U = math.pi / SCALE     # una unidad de la codificación, en radianes


def _eval_f(P, pos, m):
    """Valores (rad) del polinomio en coma flotante sobre las 2^m asignaciones."""
    a = np.zeros(1 << m, dtype=np.float64)
    for R, v in P.items():
        k = 0
        for r in R:
            k |= pos[r]
        a[k] += v
    for k in range(m):
        st = 1 << k
        t = a.reshape(-1, st << 1)
        t[:, st:] += t[:, :st]
    return a


def _float_poly(coef, vars_sorted):
    m = len(vars_sorted)
    out = {}
    for p in np.nonzero(np.abs(coef) > _DROP)[0]:
        out[frozenset(vars_sorted[k] for k in range(m) if (p >> (m - 1 - k)) & 1)] = float(coef[p])
    return out


class _Work:
    """
    Forma normal indexada por qubit para una secuencia de intercambios.

    Los campos se guardan por ETIQUETA (la posición original de cada qubit) y
    sus monomios nombran variables por etiqueta; pos[etiqueta] y lab[posición]
    dan el orden actual.  Así un intercambio no renombra nada en los qubits
    posteriores: solo reescribe los dos factores afectados y cambia el orden.
    La traducción a posiciones se hace una vez, al volcar el resultado.

    Precisión (FLOAT_MOVES, por defecto): durante toda la secuencia de
    intercambios los polinomios de θ y φ se guardan en radianes, en coma
    flotante y sin redondear.  Al volcar, cada campo reescrito se evalúa en sus
    sectores, se codifica cada valor (½ unidad como máximo) y se vuelve a
    coeficientes con la transformada de Möbius en enteros.  Un movimiento de k
    posiciones redondea así una sola vez, no k.
    """

    def __init__(self, d):
        ix = _Index(d)
        self.N = d.N
        self.sign = ix.sign
        if FLOAT_MOVES:
            self.amp = [None] + [{R: v * _U for R, v in ix.amp[L].items()} for L in range(1, d.N + 1)]
            self.phase = [None] + [{R: v * _U for R, v in ix.phase[L].items()} for L in range(1, d.N + 1)]
        else:
            self.amp, self.phase = ix.amp, ix.phase
        self.dirty = set()
        self.lab = list(range(d.N + 1))          # lab[posición] = etiqueta
        self.pos = list(range(d.N + 1))          # pos[etiqueta] = posición

    def _quantize(self, P):
        """Polinomio en radianes → coeficientes enteros, redondeando los valores."""
        V = set()
        for R in P:
            V |= R
        vs = sorted(V, key=lambda x: self.pos[x])
        m = len(vs)
        pos = {v: 1 << (m - 1 - k) for k, v in enumerate(vs)}
        return _to_poly_vals(_eval_f(P, pos, m), vs)

    def _int_poly(self, L, field):
        P = getattr(self, field)[L]
        if not FLOAT_MOVES:
            return P
        if L in self.dirty:
            return self._quantize(P)
        return {R: int(round(v / _U)) for R, v in P.items()}

    def write(self, d):
        """Vuelca el resultado en d (en el sitio), en el orden actual."""
        ea, ep, ss = {}, {}, {}
        P = self.pos

        def tr(R):
            return frozenset(P[x] for x in R)

        for L in range(1, self.N + 1):
            j = P[L]
            amp, phase = self._int_poly(L, "amp"), self._int_poly(L, "phase")
            d.amp[j - 1] = np.int32(_w(amp.get(frozenset(), 0)))
            d.phase[j - 1] = np.int32(_w(phase.get(frozenset(), 0)))
            for R, v in amp.items():
                if R and _w(v):
                    ea[(tr(R), j)] = np.int32(_w(v))
            for R, v in phase.items():
                if R and _w(v):
                    ep[(tr(R), j)] = np.int32(_w(v))
            for R in self.sign[L]:
                ss[(tr(R), j)] = -1
        d.ent_amp, d.ent_phase, d.sector_sign = ea, ep, ss

    def _add_phase(self, U, val):
        """Fase val·x_U (U ≠ ∅, etiquetas) sobre el qubit más tardío de U."""
        q = max(U, key=lambda x: self.pos[x])
        R = U - {q}
        P = self.phase[q]
        if FLOAT_MOVES:
            n = math.remainder(P.get(R, 0.0) + val, 2 * math.pi)
            if abs(n) > _DROP:
                P[R] = n
            else:
                P.pop(R, None)
            self.dirty.add(q)
            return
        n = _w(P.get(R, 0) + val)
        if n:
            P[R] = n
        else:
            P.pop(R, None)

    def swap(self, i, limit=None, budget=None):
        """Intercambia las posiciones i e i+1.  Devuelve la fase global añadida
        (radianes con FLOAT_MOVES; codificada si no).  TooBig si el soporte
        supera `limit`."""
        La, Lb = self.lab[i], self.lab[i + 1]
        A = (self.amp[La], self.phase[La], self.sign[La])
        B = (self.amp[Lb], self.phase[Lb], self.sign[Lb])
        dep = any(La in R for P in B for R in P)
        if dep:
            g = self._rewrite(La, Lb, A, B, limit, budget)
        else:
            # Independientes dado el sector: los factores no cambian
            STATS["triviales"] += 1
            g = 0
        self.lab[i], self.lab[i + 1] = Lb, La
        self.pos[La], self.pos[Lb] = i + 1, i
        return g

    def _rewrite(self, La, Lb, A, B, limit, budget):
        V = set()
        for P in A + B:
            for R in P:
                V |= R
        V.discard(La)
        vs = sorted(V, key=lambda x: self.pos[x])
        m = len(vs)
        if m > (MAX_VARS if limit is None else limit):
            STATS["abortados"] += 1
            raise TooBig(m)
        if budget is not None:
            budget[0] -= (m + 1) << (m + 2)          # ~ trabajo de este intercambio
            if budget[0] < 0:
                STATS["abortados"] += 1
                raise TooBig(m)
        STATS["intercambios"] += 1
        STATS["vars_max"] = max(STATS["vars_max"], m)

        posA = {v: 1 << (m - 1 - k) for k, v in enumerate(vs)}
        posB = {v: 1 << (m - k) for k, v in enumerate(vs)}
        posB[La] = 1                                        # x_a: bit más bajo
        if FLOAT_MOVES:
            ev = _eval_f
        else:
            def ev(P, pos, mm):
                return _dec(_eval(P, pos, mm))
        a0, a1 = _amps(ev(A[0], posA, m), ev(A[1], posA, m), _eval(A[2], posA, m, xor=True))
        b0, b1 = _amps(ev(B[0], posB, m + 1), ev(B[1], posB, m + 1), _eval(B[2], posB, m + 1, xor=True))
        # a[x][y][s] = f_a(x|s) · f_b(y|s, x)
        a = [[a0 * b0[0::2], a0 * b1[0::2]],
             [a1 * b0[1::2], a1 * b1[1::2]]]

        n = [[np.abs(a[x][y]) for y in (0, 1)] for x in (0, 1)]
        r = [np.sqrt(n[0][y] ** 2 + n[1][y] ** 2) for y in (0, 1)]
        beta = [np.where(n[0][y] > _EPS, np.angle(a[0][y]),
                         np.where(n[1][y] > _EPS, np.angle(a[1][y]), 0.0)) for y in (0, 1)]
        gamma = np.where(r[0] > _EPS, beta[0], beta[1])
        thG = np.arctan2(r[1], r[0])
        phG = np.where(r[1] > _EPS, beta[1] - gamma, 0.0)

        # h(x | s, y): rejilla de m+1 bits, y en el bit más bajo
        thH = np.empty(2 << m)
        phH = np.empty(2 << m)
        for y in (0, 1):
            thH[y::2] = np.where(r[y] > _EPS, np.arctan2(n[1][y], n[0][y]), 0.0)
            phH[y::2] = np.where(n[1][y] > _EPS, np.angle(a[1][y]) - beta[y], 0.0)

        vh = vs + [Lb]
        if FLOAT_MOVES:
            conv = lambda vals, vars_: _float_poly(_moebius_float(vals, len(vars_)), vars_)  # noqa: E731
            self.dirty.update((La, Lb))
        else:
            conv = _to_poly_vals
        self.amp[Lb] = conv(thG, vs)
        self.phase[Lb] = conv(phG, vs)
        self.sign[Lb] = set()
        self.amp[La] = conv(thH, vh)
        self.phase[La] = conv(phH, vh)
        self.sign[La] = set()

        g = 0
        for R, v in conv(gamma, vs).items():
            if R:
                self._add_phase(R, v)
            else:
                g += v
        return g


def swap_adjacent(d, i: int, limit: int | None = None, budget: list | None = None) -> float:
    """
    Intercambia las posiciones i e i+1 de la forma normal `d` (en el sitio).
    Devuelve la fase global añadida (rad).  Lanza TooBig si el soporte es
    mayor que `limit` (por defecto MAX_VARS; d queda sin tocar).
    """
    w = _Work(d)
    g = w.swap(i, limit, budget)
    w.write(d)
    return _gphase(g)


def move(d, src: int, dst: int, limit: int | None = None,
         budget: list | None = None) -> float:
    """Lleva el qubit de la posición src a dst con intercambios contiguos.
    `budget` = [trabajo restante]: si los intercambios lo agotan, TooBig
    (d queda sin tocar)."""
    w = _Work(d)
    g = 0
    if dst > src:
        for p in range(src, dst):
            g += w.swap(p, limit, budget)
    else:
        for p in range(src - 1, dst - 1, -1):
            g += w.swap(p, limit, budget)
    w.write(d)
    return _gphase(g)


def _gphase(g):
    if FLOAT_MOVES:
        return math.remainder(float(g), 2 * math.pi)
    return _w(g) * math.pi / SCALE
