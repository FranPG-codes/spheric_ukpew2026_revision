"""
spheres/_simplify.py
====================

Completado de sectores imposibles directamente sobre la forma normal, sin
construir el vector de estado del bloque.  Es el equivalente, para los caminos
nativos, de `_engine._complete_min` en el extractor.

Problema
--------
Los caminos nativos (`_native`) aplican identidades exactas sobre el cubo
booleano completo, así que también arrastran valores en los sectores de
probabilidad 0.  Ejemplo: tras CNOT(a→c) y CNOT(b→c) sobre un estado con
x_a = x_b, el ancilla queda con θ_c = π/2·(x_a ⊕ x_b) = π/2·(x_a + x_b − 2x_a x_b):
tres entradas que enlazan c con a y b, aunque en todos los sectores posibles
θ_c = 0 y el ancilla está en producto.

Validez sin el vector de estado
-------------------------------
Un sector S de los qubits anteriores a i tiene probabilidad > 0 si y solo si
cada qubit j < i toma una rama con peso: x_j = 0 exige cos θ_j(S) ≠ 0 y
x_j = 1 exige sin θ_j(S) ≠ 0.  Cada condición depende solo de x_j y del
soporte de θ_j (los qubits que aparecen en sus monomios).

Para un campo F del qubit i se toma el conjunto de variables V = cierre de
soporte(F) bajo «añadir soporte(θ_j) para cada j ∈ V» (y soporte(θ_i) para φ
y σ, que solo importan si su rama tiene peso).  Las condiciones de los qubits
de V solo dependen de variables de V, y cualquier qubit fuera de V siempre
tiene al menos una rama con peso (θ ∈ [0, π/2]), así que una asignación de V
se extiende a un sector posible si y solo si cumple las condiciones de V.  La
validez proyectada sobre V es exacta.

Coste: 2^|V| por campo, en lugar de |Q|·2^|Q| del bloque.  Si el cierre
supera MAX_VARS variables (cadenas largas, como un GHZ), se usa V = soporte
del campo y solo las condiciones de los qubits j ∈ V cuyo soporte(θ_j) cabe en
V.  Esa validez es una sobreaproximación (cada condición usada es necesaria),
así que todo sector marcado como imposible lo es de verdad: se simplifica
menos, pero nunca se cambia el estado.

Relleno
-------
El mismo que el extractor: entre el valor actual, rellenar con 0, heredar del
qubit más antiguo y heredar del más reciente, se elige el que deja menos
entradas.  Solo cambian sectores de probabilidad 0, así que el estado (y la
fase global) no cambian.
"""

from __future__ import annotations

import os

import numpy as np

from ._codec import SCALE
from ._engine import _inherit_first, _inherit_last

ENABLED = os.environ.get("SPHERIC_NATIVE_SIMPLIFY", "1") == "1"
MAX_VARS = int(os.environ.get("SPHERIC_SIMPLIFY_MAX_VARS", "8"))
_TOL = 1                       # unidades de la codificación (π/2^31 rad)
_PERIOD = 2 * SCALE
_HALF_PI = SCALE // 2

STATS = {"campos": 0, "simplificados": 0, "entradas_quitadas": 0, "parciales": 0}


def _wrap_arr(a: np.ndarray) -> np.ndarray:
    return ((a + SCALE) % _PERIOD) - SCALE


# ─── Índice por qubit ────────────────────────────────────────────────────────

class _Index:
    """Polinomios de cada qubit: amp/phase {R: coef}, sign {R}."""

    def __init__(self, d):
        N = d.N
        self.amp = [None] + [dict() for _ in range(N)]
        self.phase = [None] + [dict() for _ in range(N)]
        self.sign = [None] + [set() for _ in range(N)]
        for i in range(1, N + 1):
            if int(d.amp[i - 1]):
                self.amp[i][frozenset()] = int(d.amp[i - 1])
            if int(d.phase[i - 1]):
                self.phase[i][frozenset()] = int(d.phase[i - 1])
        for (S, i), v in d.ent_amp.items():
            if S and int(v):
                self.amp[i][S] = int(v)
        for (S, i), v in d.ent_phase.items():
            if S and int(v):
                self.phase[i][S] = int(v)
        for (S, i) in d.sector_sign:
            self.sign[i].add(S)
        self._bnd = {}

    def boundary(self, j):
        """¿Toma θ_j el valor 0 o π/2 en algún sector?  Solo entonces el
        qubit j puede hacer imposible un sector.  Se calcula una vez."""
        c = self._bnd.get(j)
        if c is None:
            vs = sorted(self.support("amp", j))
            pos = {v: 1 << (len(vs) - 1 - k) for k, v in enumerate(vs)}
            th = _eval(self.amp[j], pos, len(vs)) if len(vs) <= MAX_VARS + 4 else None
            c = True if th is None else bool(np.any(_near(th, 0) | _near(th, _HALF_PI)))
            self._bnd[j] = c
        return c

    def support(self, field, i):
        P = getattr(self, field)[i]
        if field == "sign":
            return set().union(*P) if P else set()
        out = set()
        for R in P:
            out |= R
        return out


def _closure(ix: _Index, start: set, limit: int):
    V = set(start)
    todo = list(V)
    while todo:
        j = todo.pop()
        for r in ix.support("amp", j):
            if r not in V:
                V.add(r)
                todo.append(r)
                if len(V) > limit:
                    return None
    return V


# ─── Transformadas sobre la rejilla de V ─────────────────────────────────────
# Índice p de la rejilla: la variable vars[k] (orden creciente) ocupa el bit
# m−1−k, de modo que el bit más alto es el qubit más antiguo (la misma
# convención que el extractor, que usan _inherit_first / _inherit_last).

def _mask(R, pos):
    m = 0
    for r in R:
        m |= pos[r]
    return m


def _eval(P, pos, m, xor=False):
    """Valores del polinomio en las 2^m asignaciones (transformada zeta)."""
    a = np.zeros(1 << m, dtype=np.int64)
    if xor:
        for R in P:
            a[_mask(R, pos)] ^= 1
    else:
        for R, v in P.items():
            a[_mask(R, pos)] += v
    for k in range(m):
        st = 1 << k
        t = a.reshape(-1, st << 1)
        if xor:
            t[:, st:] ^= t[:, :st]
        else:
            t[:, st:] += t[:, :st]
    return a if xor else _wrap_arr(a)


def _moebius(a, m, xor=False):
    a = a.copy()
    for k in range(m):
        st = 1 << k
        t = a.reshape(-1, st << 1)
        if xor:
            t[:, st:] ^= t[:, :st]
        else:
            t[:, st:] -= t[:, :st]
    return a if xor else _wrap_arr(a)


def _count(coef, xor):
    if xor:
        return int(np.count_nonzero(coef))
    return int(np.count_nonzero(coef[1:]))       # el término R = ∅ no es entrada


def _near(a, target):
    """|a − target| ≤ _TOL módulo π (en unidades de la codificación)."""
    r = np.remainder(a - target, SCALE)
    return (r <= _TOL) | (r >= SCALE - _TOL)


def _valid(ix, V, pos, m, extra=None):
    """valid[p]: la asignación p de V es parte de un sector posible.
    extra = (i, b): además la rama x_i = b tiene peso."""
    valid = np.ones(1 << m, dtype=bool)
    idx = np.arange(1 << m, dtype=np.int64)
    for j in V:
        if not ix.support("amp", j) <= pos.keys():
            continue                       # condición fuera de V: se omite
        th = _eval(ix.amp[j], pos, m)
        bit = (idx & pos[j]) != 0
        sin0 = _near(th, 0)
        cos0 = _near(th, _HALF_PI)
        valid &= np.where(bit, ~sin0, ~cos0)
    if extra is not None:
        i, b = extra
        th = _eval(ix.amp[i], pos, m)
        valid &= ~(_near(th, 0) if b else _near(th, _HALF_PI))
    return valid


# ─── Simplificación de un campo ──────────────────────────────────────────────

def _simplify_field(ix, i, field):
    """Devuelve el polinomio nuevo, o None si no mejora."""
    xor = field == "sign"
    P = getattr(ix, field)[i]
    if not P or (len(P) == 1 and frozenset() in P):
        return None
    start = set()
    for R in P:
        start |= R
    if field != "amp":
        start |= ix.support("amp", i)
    V = _closure(ix, start, MAX_VARS)
    STATS["campos"] += 1
    if V is None:
        STATS["parciales"] += 1             # cierre demasiado grande: validez parcial
        if len(start) > MAX_VARS:
            return None
        V = start
    if not V:
        return None
    vs = sorted(V)
    m = len(vs)
    pos = {v: 1 << (m - 1 - k) for k, v in enumerate(vs)}
    extra = None if field == "amp" else (i, 1 if field == "phase" else 0)
    if not any(ix.boundary(j) for j in vs) and (extra is None or not ix.boundary(i)):
        return None                        # ningún sector imposible a la vista
    valid = _valid(ix, vs, pos, m, extra)
    if valid.all():
        return None
    arr = _eval(P, pos, m, xor)
    n0 = len(P) if xor else len([R for R in P if R])
    best, best_n = None, n0
    zero = np.where(valid, arr, 0)
    for c in (zero, _inherit_first(arr, valid), _inherit_last(arr, valid),
              _inherit_first(zero, valid), _inherit_last(zero, valid)):
        coef = _moebius(c, m, xor)
        n = _count(coef, xor)
        if n < best_n:
            best, best_n = coef, n
    if best is None:
        return None
    inv = {pos[v]: v for v in vs}
    out = {} if not xor else set()
    for p in np.nonzero(best)[0]:
        R = frozenset(inv[b] for b in inv if p & b)
        if xor:
            out.add(R)
        else:
            out[R] = int(best[p])
    STATS["simplificados"] += 1
    STATS["entradas_quitadas"] += n0 - best_n
    return out


def simplify(d, qubits):
    """Completa los sectores imposibles de los campos de `qubits` (índices de
    la forma normal), en orden creciente.  Modifica `d` en el sitio."""
    if not ENABLED:
        return d
    from ._native import _set_poly, _set_sign_poly
    ix = _Index(d)
    qs = set(qubits)
    # también los qubits cuyos campos dependen de los cambiados (su validez cambia)
    for j in range(1, d.N + 1):
        if j not in qs and any(ix.support(f, j) & qs for f in ("amp", "phase", "sign")):
            qs.add(j)
    for i in sorted(qs):
        for field in ("amp", "phase", "sign"):
            new = _simplify_field(ix, i, field)
            if new is None:
                continue
            if field == "sign":
                ix.sign[i] = new
                _set_sign_poly(d, i, new)
            else:
                getattr(ix, field)[i] = {R: v for R, v in new.items() if v}
                if field == "amp":
                    ix._bnd.pop(i, None)
                _set_poly(d, field, i, new)
    return d
