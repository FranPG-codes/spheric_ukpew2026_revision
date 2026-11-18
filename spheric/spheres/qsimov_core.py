"""
spheres/qsimov_core.py
======================

Núcleo de cálculo de QSimov basado en el modelo de esferas (Spheric).

Implementa la misma interfaz de funciones que el módulo C ``doki`` que usa
QSimov (``registry_new``, ``registry_apply``, ``registry_measure``…), de modo
que las estructuras de QSimov (QRegistry, QSystem, QCircuit, QGate…) pueden
funcionar sobre la forma normal de esferas sin cambiar su código:

    import qsimov as qj
    from spheres import qsimov_core as sdoki

    s = qj.QSystem(3, doki=sdoki)
    s = s.apply_gate("H", targets=0)
    s = s.apply_gate("X", targets=1, controls=0)
    s, bits = s.measure([0, 1])

    qj.connectors.qsimovapi.execute(circuito, core=sdoki, shots=100)

Es la generalización a N qubits entrelazados de ``qsimov/cores/bdoki.py``
(esferas de Bloch de un solo qubit, sin puertas controladas).

Convenciones
------------
· Doki: el qubit con id k es el bit k del índice (k = 0 → bit menos
  significativo).  En la forma normal el orden de los qubits importa (cada
  qubit se condiciona a los anteriores), y lo fija QUBIT_ORDER:
    "lsb" (por defecto): q = k + 1.  Una CNOT con el control en un id menor
          que el target es «hacia delante» y se aplica de forma nativa.
    "msb": q = N − k; el índice del vector de estado coincide sin permutar
          (convención de la versión 0.2.0).
  Se puede fijar con la variable de entorno SPHERIC_QUBIT_ORDER.
· Matriz de una puerta de varios targets: el bit k del índice de fila/columna
  corresponde a targets[k] (mismo convenio que doki/qops.c).
· Fase global: la forma normal no guarda la fase global (la extracción la
  normaliza).  El registro la conserva aparte (``gphase``) para que
  registry_get devuelva exactamente las mismas amplitudes que doki, también
  con canonical=False.

Estrategia de cálculo
---------------------
Cada puerta actúa solo sobre la componente entrelazada Q de los qubits que
toca: se extrae el bloque de forma normal de Q, se construye su vector de
estado (2^|Q|), se aplica la matriz y se vuelve a extraer la forma normal.
El resto de qubits no se toca.  Las puertas diagonales de un qubit sin
controles se aplican en O(1).  La medida colapsa y ELIMINA el qubit medido,
como hace doki.

Dependencias
------------
Las matrices de las puertas de QSimov llegan como objetos de doki
(``SimpleGate.gate``); se leen con ``doki.gate_get``.  registry_density se
delega en doki.  El resto no usa doki.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ._codec import encode, SCALE
from . import _native
from . import _simplify
from . import _swap
from ._engine import (
    NormalFormData,
    zero_data,
    _build_state_data,
    _extract_nfN_from_statevec,
)

__all__ = [
    "SphericRegistry",
    "gate_new", "gate_get",
    "registry_new", "registry_new_data", "registry_clone", "registry_del",
    "registry_get", "registry_apply", "registry_join", "registry_measure",
    "registry_prob", "registry_density", "registry_mem",
]

_EPS = 1e-14

# Caminos nativos (puertas aplicadas sobre la forma normal, sin bloque).
# NATIVE = False reproduce el comportamiento anterior (todo por bloque salvo
# la fase de un qubit sin controles), útil para comparar.
NATIVE = True
STATS = {"diagonal": 0, "x_controlada": 0, "intercambio": 0, "sufijo": 0, "bloque": 0,
         "bloque_max": 0, "swaps": 0}
SUFFIX = __import__("os").environ.get("SPHERIC_SUFFIX", "1") == "1"
MAX_BLOCK = int(__import__("os").environ.get("SPHERIC_MAX_BLOCK", "22"))
# Cada entrada de la forma normal es un objeto Python (~350 B con su clave);
# por encima de este número la forma normal ya no compensa frente al vector
# de estado y el proceso se acerca al límite de memoria.
MAX_ENTRIES = int(__import__("os").environ.get("SPHERIC_MAX_ENTRIES", "300000"))
LOG = None                     # lista: (camino, |Q|, tamaño construido) por puerta no nativa


def _count(path: str, block: int) -> None:
    STATS[path] += 1
    if block > STATS["bloque_max"]:
        STATS["bloque_max"] = block


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0


# Orden de los qubits en la forma normal respecto a los ids de QSimov.
#   "lsb": el id 0 de QSimov es el PRIMER qubit de la forma normal (q = id + 1).
#          Una CNOT con el control en un id menor que el target (la convención
#          habitual: controls=0, targets=1) es «hacia delante» y se aplica de
#          forma nativa.
#   "msb": el id 0 es el ÚLTIMO qubit (q = N − id); el índice del vector de
#          estado coincide sin permutar (comportamiento de la versión 0.2.0).
# Se puede cambiar antes de crear registros (no mezclar registros de ambos).
QUBIT_ORDER = __import__("os").environ.get("SPHERIC_QUBIT_ORDER", "lsb")


def _q(p: int, N: int) -> int:
    """id de QSimov → qubit de la forma normal (1-indexado)."""
    return p + 1 if QUBIT_ORDER == "lsb" else N - p


def _bitrev(N: int) -> np.ndarray:
    idx = np.arange(1 << N, dtype=np.int64)
    out = np.zeros_like(idx)
    for b in range(N):
        out |= ((idx >> b) & 1) << (N - 1 - b)
    return out


def _to_doki_order(v: np.ndarray, N: int) -> np.ndarray:
    """Vector en el orden de la forma normal → orden de índices de doki."""
    return v if QUBIT_ORDER == "msb" else v[_bitrev(N)]


def _nf_index(i: int, N: int) -> int:
    if QUBIT_ORDER == "msb":
        return i
    return int(format(i, f"0{N}b")[::-1], 2) if N else 0
_PERIOD = 2 * SCALE
_FULL_VECTOR_MAX_QUBITS = 20     # por encima, registry_get calcula amplitud a amplitud


def _real_doki():
    """Módulo doki original (solo para leer matrices de puertas y densidades)."""
    import importlib
    import sys
    mod = sys.modules.get("_spheric_real_doki")
    if mod is None:
        cur = sys.modules.get("doki")
        if cur is not None and getattr(cur, "__name__", "") != __name__ \
                and hasattr(cur, "gate_get"):
            mod = cur
        else:
            # doki puede estar sustituido por este módulo en sys.modules
            saved = sys.modules.pop("doki", None)
            try:
                mod = importlib.import_module("doki")
            finally:
                if saved is not None:
                    sys.modules["doki"] = saved
        sys.modules["_spheric_real_doki"] = mod
    return mod


# ─────────────────────────────────────────────────────────────────────────────
# Registro
# ─────────────────────────────────────────────────────────────────────────────

class SphericRegistry:
    """
    Estado de un registro: forma normal + fase global.

        |ψ⟩ = e^{i·gphase} · Σ_x A_x |x⟩,   A_x = amplitud de la forma normal

    Es inmutable: todas las operaciones devuelven un registro nuevo.
    """

    __slots__ = ("nf", "gphase", "_vec")

    def __init__(self, nf: NormalFormData, gphase: float = 0.0):
        n = len(nf.ent_amp) + len(nf.ent_phase) + len(nf.sector_sign)
        if n > MAX_ENTRIES:
            raise MemoryError(f"Spheric: la forma normal tiene {n} entradas "
                              f"(límite SPHERIC_MAX_ENTRIES={MAX_ENTRIES})")
        self.nf = nf
        self.gphase = float(gphase)
        self._vec = None

    @property
    def num_qubits(self) -> int:
        return self.nf.N

    def statevector(self) -> np.ndarray:
        """Vector de estado completo (con fase global), en caché."""
        if self._vec is None:
            v = _to_doki_order(np.asarray(_build_state_data(self.nf), dtype=np.complex128),
                               self.nf.N)
            if self.gphase:
                v = v * np.exp(1j * self.gphase)
            self._vec = v
        return self._vec

    def amplitude(self, index: int) -> complex:
        """Una sola amplitud, sin construir el vector (coste ∝ entradas)."""
        return np.exp(1j * self.gphase) * _nf_amplitude(self.nf, _nf_index(index, self.nf.N))

    def __repr__(self) -> str:
        return (f"SphericRegistry(N={self.nf.N}, "
                f"ent_amp={len(self.nf.ent_amp)}, ent_phase={len(self.nf.ent_phase)}, "
                f"sector_sign={len(self.nf.sector_sign)})")


# ─────────────────────────────────────────────────────────────────────────────
# Utilidades sobre la forma normal
# ─────────────────────────────────────────────────────────────────────────────

def _nf_amplitude(nf: NormalFormData, x: int) -> complex:
    """A_x = ∏ᵢ fᵢ(xᵢ | Sᵢ), sumando solo las entradas dispersas activas."""
    N = nf.N
    POS = math.pi / SCALE
    ones: set = set()
    amp = 1.0 + 0.0j
    by_q_amp: dict = {}
    by_q_ph: dict = {}
    by_q_sg: dict = {}
    for (S, j), v in nf.ent_amp.items():
        by_q_amp.setdefault(j, []).append((S, int(v)))
    for (S, j), v in nf.ent_phase.items():
        by_q_ph.setdefault(j, []).append((S, int(v)))
    for (S, j) in nf.sector_sign:
        by_q_sg.setdefault(j, []).append(S)
    for q in range(1, N + 1):
        bit = (x >> (N - q)) & 1
        th = int(nf.amp[q - 1]) + sum(v for S, v in by_q_amp.get(q, ()) if S <= ones)
        if bit == 0:
            sg = sum(1 for S in by_q_sg.get(q, ()) if S <= ones) & 1
            f = math.cos(th * POS) * (-1.0 if sg else 1.0)
        else:
            ph = int(nf.phase[q - 1]) + sum(v for S, v in by_q_ph.get(q, ()) if S <= ones)
            f = np.exp(1j * ph * POS) * math.sin(th * POS)
            ones.add(q)
        amp *= f
        if amp == 0:
            return 0j
    return complex(amp)


def _component(nf: NormalFormData, qubits) -> list:
    """Unión de las componentes conexas (por cualquier entrada condicionada)."""
    parent = list(range(nf.N + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for dct in (nf.ent_amp, nf.ent_phase, nf.sector_sign):
        for (S, j) in dct:
            for s in S:
                ra, rb = find(s), find(j)
                if ra != rb:
                    parent[ra] = rb
    roots = {find(q) for q in qubits}
    return [q for q in range(1, nf.N + 1) if find(q) in roots]


def _block(nf: NormalFormData, Q: list) -> NormalFormData:
    """Sub-forma normal de los qubits Q (ordenados), reindexada 1..|Q|."""
    g2l = {g: l + 1 for l, g in enumerate(Q)}
    Qs = set(Q)

    def tr(dct):
        return {(frozenset(g2l[s] for s in S), g2l[j]): v
                for (S, j), v in dct.items() if j in Qs}

    return NormalFormData(
        N=len(Q),
        amp=np.array([nf.amp[g - 1] for g in Q], dtype=np.int32),
        phase=np.array([nf.phase[g - 1] for g in Q], dtype=np.int32),
        ent_amp=tr(nf.ent_amp),
        ent_phase=tr(nf.ent_phase),
        sector_sign=tr(nf.sector_sign),
    )


def _replace_block(nf: NormalFormData, Q: list, loc: Optional[NormalFormData],
                   removed: Optional[int] = None) -> NormalFormData:
    """
    Sustituye los parámetros de los qubits Q por los del bloque `loc`.

    Si `removed` es un qubit de Q, ese qubit desaparece del registro (N → N−1)
    y `loc` describe Q∖{removed} en orden; los índices posteriores se
    desplazan una posición.  Como Q es una unión de componentes conexas,
    ninguna entrada fuera de Q hace referencia a qubits de Q.
    """
    Qs = set(Q)
    N = nf.N
    if removed is None:
        new_of = {q: q for q in range(1, N + 1)}
        N_new = N
        Q_kept = list(Q)
    else:
        new_of = {q: (q if q < removed else q - 1)
                  for q in range(1, N + 1) if q != removed}
        N_new = N - 1
        Q_kept = [q for q in Q if q != removed]

    amp = np.zeros(N_new, dtype=np.int32)
    phase = np.zeros(N_new, dtype=np.int32)
    for q, nq in new_of.items():
        if q not in Qs:
            amp[nq - 1] = nf.amp[q - 1]
            phase[nq - 1] = nf.phase[q - 1]

    def keep(dct):
        return {(frozenset(new_of[s] for s in S), new_of[j]): v
                for (S, j), v in dct.items() if j not in Qs}

    out = NormalFormData(N=N_new, amp=amp, phase=phase,
                         ent_amp=keep(nf.ent_amp),
                         ent_phase=keep(nf.ent_phase),
                         sector_sign=keep(nf.sector_sign))
    if loc is not None and Q_kept:
        l2n = {l + 1: new_of[g] for l, g in enumerate(Q_kept)}
        for l, g in enumerate(Q_kept):
            out.amp[new_of[g] - 1] = loc.amp[l]
            out.phase[new_of[g] - 1] = loc.phase[l]
        for name in ("ent_amp", "ent_phase", "sector_sign"):
            dst = getattr(out, name)
            for (S, j), v in getattr(loc, name).items():
                dst[(frozenset(l2n[s] for s in S), l2n[j])] = v
    return out


def _extract_with_phase(w: np.ndarray) -> tuple:
    """
    Forma normal de un vector normalizado w, más la fase global que la
    extracción descarta:  w = e^{iδ} · vector(forma normal).
    """
    w = np.asarray(w, dtype=np.complex128)
    w[np.abs(w) < _EPS] = 0.0
    loc = _extract_nfN_from_statevec(w)
    r = np.asarray(_build_state_data(loc), dtype=np.complex128)
    k = int(np.argmax(np.abs(w)))
    delta = float(np.angle(w[k] / r[k])) if abs(r[k]) > _EPS else 0.0
    return loc, delta


def _apply_matrix(v: np.ndarray, n: int, U: np.ndarray, pos_targets: list,
                  pos_controls: list, pos_anticontrols: list) -> np.ndarray:
    """
    Aplica U (2^k × 2^k) al vector v de n qubits, con la semántica de doki:
    el bit k del índice de U corresponde a pos_targets[k] (posiciones de bit).
    """
    k = len(pos_targets)
    x = np.arange(1 << n, dtype=np.int64)
    tmask = 0
    for p in pos_targets:
        tmask |= 1 << p
    cond = (x & tmask) == 0
    for p in pos_controls:
        cond &= ((x >> p) & 1) == 1
    for p in pos_anticontrols:
        cond &= ((x >> p) & 1) == 0
    base = x[cond]
    idx = np.empty((base.size, 1 << k), dtype=np.int64)
    for j in range(1 << k):
        off = 0
        for t in range(k):
            if (j >> t) & 1:
                off |= 1 << pos_targets[t]
        idx[:, j] = base | off
    out = v.copy()
    out[idx] = v[idx] @ U.T
    return out


def _gate_matrix(gate) -> np.ndarray:
    """Matriz compleja de una puerta: objeto doki, matriz sympy/numpy o lista."""
    if hasattr(gate, "tolist") or isinstance(gate, (list, tuple)):
        try:
            return np.array(gate, dtype=np.complex128)
        except TypeError:
            pass
    try:
        return np.array(gate.evalf().tolist(), dtype=np.complex128)   # sympy
    except AttributeError:
        pass
    return np.array(_real_doki().gate_get(gate, False), dtype=np.complex128)


# ─────────────────────────────────────────────────────────────────────────────
# Interfaz doki
# ─────────────────────────────────────────────────────────────────────────────

def gate_new(num_qubits, matrix, verbose=False):
    """Las puertas se guardan como matriz numpy (no hace falta objeto C)."""
    m = np.array(matrix, dtype=np.complex128)
    if m.shape != (1 << num_qubits, 1 << num_qubits):
        raise ValueError("La matriz no corresponde al número de qubits")
    return m


def gate_get(gate, verbose=False):
    return _gate_matrix(gate).tolist()


def registry_new(num_qubits, verbose=False):
    if num_qubits < 1:
        raise ValueError("num_qubits must be greater than 0")
    return SphericRegistry(zero_data(int(num_qubits)))


def registry_new_data(num_qubits, values, verbose=False):
    v = np.array(values, dtype=np.complex128)
    if v.size != 1 << num_qubits:
        raise ValueError("El número de valores no es 2^num_qubits")
    norm = np.linalg.norm(v)
    if norm == 0:
        raise ValueError("Vector de estado nulo")
    v = _to_doki_order(v, num_qubits)          # la permutación es su propia inversa
    nf, delta = _extract_with_phase(v / norm)
    return SphericRegistry(nf, delta)


def registry_clone(registry, num_threads=-1, verbose=False):
    return SphericRegistry(registry.nf.copy(), registry.gphase)


def registry_del(registry, verbose=False):
    return None


def registry_mem(registry, verbose=False):
    """Memoria aproximada (bytes) de la forma normal."""
    nf = registry.nf
    return int(8 * nf.N + 16 * (len(nf.ent_amp) + len(nf.ent_phase)
                                 + len(nf.sector_sign)))


def registry_get(registry, id, canonical=False, verbose=False):
    """
    Amplitud del índice `id`.  canonical=True reproduce get_global_phase de
    doki: se elimina la fase de la primera amplitud no nula SOLO si tiene
    parte imaginaria (una primera amplitud real negativa se mantiene).
    """
    N = registry.num_qubits
    if N <= _FULL_VECTOR_MAX_QUBITS:
        v = registry.statevector()
        val = complex(v[id])
        if canonical:
            nz = np.flatnonzero(np.abs(v) > 0)
            if nz.size:
                first = v[nz[0]]
                if abs(first.imag) > _EPS:
                    val *= np.exp(-1j * np.angle(first))
        return val
    val = complex(registry.amplitude(id))
    if canonical:
        raise NotImplementedError(
            f"canonical=True solo está disponible hasta {_FULL_VECTOR_MAX_QUBITS} qubits")
    return val


def _changed(old: NormalFormData, new: NormalFormData) -> set:
    """Qubits (forma normal) con algún campo distinto entre old y new."""
    out = set(int(i) + 1 for i in np.nonzero((old.amp != new.amp) | (old.phase != new.phase))[0])
    for a, b in ((old.ent_amp, new.ent_amp), (old.ent_phase, new.ent_phase),
                 (old.sector_sign, new.sector_sign)):
        for k in a.keys() ^ b.keys():
            out.add(k[1])
        for k in a.keys() & b.keys():
            if a[k] != b[k]:
                out.add(k[1])
    return out


_QUARTER = int(encode(math.pi / 4))
_NOISE = 64                    # unidades de la codificación (~1e-7 rad)


def _suffix_sets(nf: NormalFormData, T: list, C: list):
    """
    D = qubits que hay que re-extraer: los targets, los controles posteriores
    al primer target t y, por cierre, todo qubit posterior que dependa de D.
    P = variables anteriores a t de las que dependen los campos de D (y los
    controles anteriores a t).  Si alguna variable de P es posterior a t, se
    mete en D, para que P quede entero antes de t.
    """
    deps: dict = {}
    for dct in (nf.ent_amp, nf.ent_phase, nf.sector_sign):
        for (S, j) in dct:
            if S:
                deps.setdefault(j, set()).update(S)
    t = min(T)
    D = set(T) | {c for c in C if c > t}
    while True:
        for j in range(t + 1, nf.N + 1):
            if j not in D and deps.get(j, set()) & D:
                D.add(j)
        P = set()
        for j in D:
            P |= deps.get(j, set())
        P -= D
        P |= {c for c in C if c < t}
        late = {q for q in P if q > t}
        if not late:
            return D, P
        D |= late


def _apply_suffix(nf: NormalFormData, U: np.ndarray, T: list, C: list, A: list,
                  nQ: int):
    """
    Aplica U re-extrayendo solo el sufijo D (ver _suffix_sets).

    Se construye una forma normal auxiliar con P ∪ D: los qubits de P en
    superposición uniforme (θ = π/4, sin fase), los de D con sus campos.
    Su vector es 2^{−|P|/2}·Σ_p |p⟩⊗|ψ_D(p)⟩, el estado condicional de D para
    cada asignación p.  Tras aplicar U y extraer, los qubits de D salen con
    sus campos nuevos (polinomios en P ∪ D) y los de P siguen con θ = π/4
    (U es unitaria en D, las marginales de P no cambian) más una fase γ(p):
    la fase común que U deja en cada sector, que se suma a los qubits reales
    de P como monomios.  Coste 2^{|P|+|D|} en lugar de 2^{|Q|}.

    Devuelve (forma normal, fase global, tamaño) o None si no compensa.
    """
    D, P = _suffix_sets(nf, T, C + A)
    m = len(D) + len(P)
    if m >= nQ or m > MAX_BLOCK:
        return None
    order = sorted(P | D)
    g2l = {g: l + 1 for l, g in enumerate(order)}
    def tr(dct):
        return {(frozenset(g2l[s] for s in S), g2l[j]): v
                for (S, j), v in dct.items() if j in D}

    aux = NormalFormData(
        N=m,
        amp=np.array([_QUARTER if g in P else nf.amp[g - 1] for g in order], dtype=np.int32),
        phase=np.array([0 if g in P else nf.phase[g - 1] for g in order], dtype=np.int32),
        ent_amp=tr(nf.ent_amp), ent_phase=tr(nf.ent_phase), sector_sign=tr(nf.sector_sign))
    v = np.asarray(_build_state_data(aux), dtype=np.complex128)

    def bpos(q):
        return m - g2l[q]

    w = _apply_matrix(v, m, U, [bpos(q) for q in T], [bpos(q) for q in C],
                      [bpos(q) for q in A])
    loc, delta = _extract_with_phase(w)

    # Los qubits de P deben seguir uniformes y sin signo
    Pl = {g2l[g] for g in P}
    for l in Pl:
        if abs(int(loc.amp[l - 1]) - _QUARTER) > _NOISE:
            return None
    for (S, j), val in loc.ent_amp.items():
        if j in Pl and abs(int(val)) > _NOISE:
            return None
    if any(j in Pl for (S, j) in loc.sector_sign):
        return None

    new = _replace_block(nf, sorted(D), None)
    l2g = {l: g for g, l in g2l.items()}
    for g in D:
        l = g2l[g]
        new.amp[g - 1] = loc.amp[l - 1]
        new.phase[g - 1] = loc.phase[l - 1]
    for name in ("ent_amp", "ent_phase", "sector_sign"):
        dst = getattr(new, name)
        for (S, j), val in getattr(loc, name).items():
            if l2g[j] in D:
                dst[(frozenset(l2g[s] for s in S), l2g[j])] = val
    # Fase común γ(p) hacia los qubits reales de P
    g = 0
    for l in sorted(Pl):
        q = l2g[l]
        if int(loc.phase[l - 1]):         # toda la fase común, sin umbral: es parte del estado
            g += _native._add_phase_monomial(new, frozenset([q]), int(loc.phase[l - 1]))
    for (S, j), val in loc.ent_phase.items():
        if j in Pl and int(val):
            U_ = frozenset(l2g[s] for s in S) | {l2g[j]}
            g += _native._add_phase_monomial(new, U_, int(val))
    _simplify.simplify(new, D)
    return new, delta + _native._w(g) * math.pi / SCALE, m


def _apply_x_swapped(nf: NormalFormData, U: np.ndarray, t: int, C: set):
    nQ = len(_component(nf, [t] + sorted(C)))
    lim = min(MAX_BLOCK - 4, max(_swap.MAX_VARS, nQ - 1))
    bud = [_swap.BUDGET * nQ * (1 << nQ) * 4] if _swap.BUDGET > 0 else None
    """
    X controlada con algún control posterior al target t: se lleva el target
    detrás del último control (intercambios contiguos), se aplica la X
    controlada nativa y se devuelve el target a su posición.  None si algún
    intercambio supera _swap.MAX_VARS.
    """
    k = max(C)
    work = nf.copy()
    try:
        g = _swap.move(work, t, k, lim, bud)
        C2 = {c - 1 if t < c <= k else c for c in C}
        work, g1 = _native.apply_diagonal(work, [float(np.angle(U[1, 0])), float(np.angle(U[0, 1]))],
                                          [k], C2, set())
        work, g2 = _native.apply_controlled_x(work, k, C2)
        g3 = _swap.move(work, k, t, lim, bud)
    except _swap.TooBig:
        return None
    _simplify.simplify(work, set(range(t, k + 1)))
    return work, g + g1 + g2 + g3, 2 * (k - t)


def _apply_gate_moved(nf: NormalFormData, U: np.ndarray, t: int, last: int, nQ: int):
    """
    Puerta de un qubit sobre t cuando hay qubits posteriores que dependen de
    él: se lleva t a la última posición de su componente, donde la puerta es
    local a su factor (camino por sufijo con D = {t}), y se devuelve.
    """
    D, _ = _suffix_sets(nf, [t], [])
    if len(D) == 1 or last <= t:
        return None
    work = nf.copy()
    try:
        lim = min(MAX_BLOCK - 4, max(_swap.MAX_VARS, nQ - 1))
        bud = [_swap.BUDGET * nQ * (1 << nQ) * 4] if _swap.BUDGET > 0 else None
        g = _swap.move(work, t, last, lim, bud)
        res = _apply_suffix(work, U, [last], [], [], 1 << 30)
        if res is None:
            return None
        work, delta, m = res
        g += _swap.move(work, last, t, lim, bud)
    except _swap.TooBig:
        return None
    _simplify.simplify(work, set(range(t, last + 1)))
    return work, delta + g, m, 2 * (last - t)


def registry_apply(registry, gate, target_list, control_set, anticontrol_set,
                   num_threads=-1, verbose=False):
    """Aplica una puerta arbitraria (matriz) con controles y anticontroles."""
    nf = registry.nf
    N = nf.N
    U = _gate_matrix(gate)
    targets = list(target_list)
    controls = set(control_set or ())
    anticontrols = set(anticontrol_set or ())
    if U.shape != (1 << len(targets), 1 << len(targets)):
        raise ValueError("La matriz no corresponde al número de targets")
    for p in targets + list(controls) + list(anticontrols):
        if not (0 <= p < N):
            raise ValueError(f"Qubit {p} fuera de rango [0,{N - 1}]")

    # ── Caminos nativos: la puerta se aplica sobre la forma normal ─────────
    if NATIVE:
        q_t = [_q(p, N) for p in targets]
        q_c = {_q(p, N) for p in controls}
        q_a = {_q(p, N) for p in anticontrols}
        offdiag = U - np.diag(np.diag(U))
        if np.all(np.abs(offdiag) < _EPS) and np.allclose(np.abs(np.diag(U)), 1, atol=1e-9):
            # 1. diagonal (Z, S, T, P, RZ, CZ, CP, CRZ, ZZ, …)
            new, g = _native.apply_diagonal(nf, list(np.angle(np.diag(U))), q_t, q_c, q_a)
            _simplify.simplify(new, _changed(nf, new))
            _count("diagonal", 0)
            return SphericRegistry(new, registry.gphase + g)
        if (len(targets) == 1 and not anticontrols
                and abs(U[0, 0]) < _EPS and abs(U[1, 1]) < _EPS
                and (not q_c or max(q_c) < q_t[0])
                and abs(abs(U[0, 1]) - 1) < 1e-9 and abs(abs(U[1, 0]) - 1) < 1e-9):
            # 2. X controlada con controles anteriores (X, CNOT, Toffoli; Y, …)
            #    [[0, a], [b, 0]] = X · diag(b, a)
            t = q_t[0]
            new, g1 = _native.apply_diagonal(nf, [float(np.angle(U[1, 0])), float(np.angle(U[0, 1]))],
                                             [t], q_c, set())
            new, g2 = _native.apply_controlled_x(new, t, q_c)
            _simplify.simplify(new, _changed(nf, new))
            _count("x_controlada", 0)
            return SphericRegistry(new, registry.gphase + g1 + g2)
        if (_swap.ENABLED and len(targets) == 1 and not anticontrols and q_c
                and max(q_c) > q_t[0]
                and abs(U[0, 0]) < _EPS and abs(U[1, 1]) < _EPS
                and abs(abs(U[0, 1]) - 1) < 1e-9 and abs(abs(U[1, 0]) - 1) < 1e-9):
            # 3. X controlada con algún control posterior: intercambios + nativa
            res = _apply_x_swapped(nf, U, q_t[0], q_c)
            if res is not None:
                new, g, nsw = res
                _count("intercambio", 0)
                STATS["swaps"] += nsw
                if LOG is not None:
                    LOG.append(("intercambio", 0, 0))
                return SphericRegistry(new, registry.gphase + g)
    elif (len(targets) == 1 and not controls and not anticontrols
            and abs(U[0, 1]) < _EPS and abs(U[1, 0]) < _EPS
            and abs(U[0, 0]) > _EPS):
        # Núcleo 0.2.0: solo la fase de un qubit sin controles era O(1)
        q = _q(targets[0], N)
        phi = float(np.angle(U[1, 1] / U[0, 0]))
        new = nf.copy()
        n_old = int(new.phase[q - 1])
        new.phase[q - 1] = ((n_old + int(encode(phi)) + SCALE) % _PERIOD) - SCALE
        _count("diagonal", 0)
        return SphericRegistry(new, registry.gphase + float(np.angle(U[0, 0])))

    involved = [_q(p, N) for p in targets + sorted(controls) + sorted(anticontrols)]
    Q = _component(nf, involved)
    nQ = len(Q)

    # ── Puerta de un qubit con dependientes: llevarlo al final y volver ────
    if (NATIVE and SUFFIX and _swap.ENABLED_H and len(targets) == 1
            and not controls and not anticontrols):
        res = _apply_gate_moved(nf, U, _q(targets[0], N), max(Q), nQ)
        if res is not None:
            new, delta, m, nsw = res
            _count("intercambio", m)
            STATS["swaps"] += nsw
            if LOG is not None:
                LOG.append(("intercambio", nQ, m))
            return SphericRegistry(new, registry.gphase + delta)

    # ── Camino por sufijo: solo los qubits desde el target en adelante ─────
    if NATIVE and SUFFIX:
        q_t = [_q(p, N) for p in targets]
        q_c = [_q(p, N) for p in controls]
        q_a = [_q(p, N) for p in anticontrols]
        res = _apply_suffix(nf, U, q_t, q_c, q_a, nQ)
        if res is not None:
            new, delta, m = res
            _count("sufijo", m)
            if LOG is not None:
                LOG.append(("sufijo", nQ, m))
            return SphericRegistry(new, registry.gphase + delta)
    if nQ > MAX_BLOCK:
        raise MemoryError(f"Spheric: la puerta necesita un bloque de {nQ} qubits "
                          f"(límite SPHERIC_MAX_BLOCK={MAX_BLOCK})")
    loc = _block(nf, Q)
    v = np.asarray(_build_state_data(loc), dtype=np.complex128)

    # posición de bit (dentro del bloque) de un id global de doki
    def bpos(p):
        return nQ - (Q.index(_q(p, N)) + 1)

    w = _apply_matrix(v, nQ, U, [bpos(p) for p in targets],
                      [bpos(p) for p in controls],
                      [bpos(p) for p in anticontrols])
    loc_new, delta = _extract_with_phase(w)
    _count("bloque", nQ)
    if LOG is not None:
        LOG.append(("bloque", nQ, nQ))
    return SphericRegistry(_replace_block(nf, Q, loc_new),
                           registry.gphase + delta)


def registry_join(most_registry, least_registry, num_threads=-1, verbose=False):
    """Producto tensorial: los qubits de `most` pasan a ser los más significativos."""
    a, b = most_registry.nf, least_registry.nf
    if QUBIT_ORDER == "lsb":                   # los ids bajos (least) van primero
        a, b = b, a
    Na = a.N

    def sh(dct):
        return {(frozenset(s + Na for s in S), j + Na): v for (S, j), v in dct.items()}

    nf = NormalFormData(
        N=a.N + b.N,
        amp=np.concatenate([a.amp, b.amp]).astype(np.int32),
        phase=np.concatenate([a.phase, b.phase]).astype(np.int32),
        ent_amp={**a.ent_amp, **sh(b.ent_amp)},
        ent_phase={**a.ent_phase, **sh(b.ent_phase)},
        sector_sign={**a.sector_sign, **sh(b.sector_sign)},
    )
    return SphericRegistry(nf, most_registry.gphase + least_registry.gphase)


def _prob_one(registry: SphericRegistry, pos: int) -> float:
    """P(bit pos = 1), usando solo la componente entrelazada del qubit."""
    nf = registry.nf
    N = nf.N
    q = _q(pos, N)
    Q = _component(nf, [q])
    loc = _block(nf, Q)
    v = np.asarray(_build_state_data(loc))
    bit = (np.arange(1 << len(Q)) >> (len(Q) - (Q.index(q) + 1))) & 1
    pv = np.abs(v) ** 2
    return float(pv[bit == 1].sum() / pv.sum())


def registry_prob(registry, qubit_id, num_threads=-1, verbose=False):
    return _prob_one(registry, int(qubit_id))


def _measure_remove(registry: SphericRegistry, pos: int, roll: float) -> tuple:
    """
    Mide el qubit de posición `pos` con la regla de doki (resultado 1 si
    P(1) > roll), colapsa y elimina el qubit.  Devuelve (bit, registro|None).
    """
    nf = registry.nf
    N = nf.N
    q = _q(pos, N)
    Q = _component(nf, [q])
    nQ = len(Q)
    i_l = Q.index(q) + 1
    if nQ > MAX_BLOCK:
        raise MemoryError(f"Spheric: la puerta necesita un bloque de {nQ} qubits "
                          f"(límite SPHERIC_MAX_BLOCK={MAX_BLOCK})")
    loc = _block(nf, Q)
    v = np.asarray(_build_state_data(loc), dtype=np.complex128)
    p_b = nQ - i_l                                     # posición de bit en el bloque
    x = np.arange(1 << nQ, dtype=np.int64)
    bit = (x >> p_b) & 1
    pv = np.abs(v) ** 2
    p1 = float(pv[bit == 1].sum() / pv.sum())
    b = int(p1 > roll)
    sel = x[bit == b]                                  # orden creciente
    w = v[sel]
    norm = np.linalg.norm(w)
    if norm == 0:
        raise RuntimeError("Probabilidad nula en la medida; informe del error.")
    w = w / norm
    if N == 1:
        return b, None
    if nQ == 1:                                         # el qubit iba solo
        delta = float(np.angle(w[0]))
        return b, SphericRegistry(_replace_block(nf, Q, None, removed=q),
                                  registry.gphase + delta)
    loc_new, delta = _extract_with_phase(w)            # bloque de nQ−1 qubits
    return b, SphericRegistry(_replace_block(nf, Q, loc_new, removed=q),
                              registry.gphase + delta)


def registry_measure(registry, mask, roll_list, num_threads=-1, verbose=False):
    """
    Mide los qubits indicados en `mask` (bit k → qubit k) y los elimina.

    Mismo protocolo que doki: se recorren los qubits del más significativo al
    menos significativo; cada medido consume una tirada de `roll_list`; la
    lista de resultados tiene un elemento por qubit inicial (posición i →
    qubit N−1−i), con True/False si se midió y None si no.  Si se miden
    todos los qubits, el registro devuelto es None.
    """
    N = registry.num_qubits
    result = []
    roll_id = 0
    reg = registry
    for i in range(N):
        cur = N - i - 1
        if mask & (1 << cur):
            if reg is None:
                raise ValueError("Could not measure non_existant qubits")
            roll = float(roll_list[roll_id])
            if not (0 <= roll < 1):
                raise ValueError("roll not in interval [0, 1)!")
            roll_id += 1
            b, reg = _measure_remove(reg, cur, roll)
            result.append(bool(b))
        else:
            result.append(None)
    return reg, result


def registry_density(registry, verbose=False):
    """Matriz densidad: se delega en doki a partir del vector de estado."""
    d = _real_doki()
    n = registry.num_qubits
    tmp = d.registry_new_data(n, registry.statevector().tolist(), False)
    return d.registry_density(tmp, verbose)
