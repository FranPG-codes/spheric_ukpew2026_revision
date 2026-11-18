"""
spheres/measure.py
==================

Operaciones de medida para NormalFormData.

─────────────────────────────────────────────────────────
  Modelo de coste de medida
─────────────────────────────────────────────────────────

La factorización NF  Ψ(x) = ∏ fᵢ(xᵢ|S)  permite muestrear cada qubit
de forma SECUENCIAL con coste O(1) por qubit (O(2^|S|) en el peor caso,
pero O(1) para estados sparse o de producto):

    Paso i:  S = {j < i : xⱼ = 1}   ← conocido de pasos anteriores

             θᵢ(S) = θ_{∅,i} + Σ_{∅≠T⊆S} θ_{T,i}   (acumulación sparse)

             P(xᵢ=0 | S) = cos²(θᵢ(S))
             P(xᵢ=1 | S) = sin²(θᵢ(S))

             Muestrear xᵢ ∈ {0,1}  →  actualizar S.

Nota fundamental: sector_sign y ent_phase codifican signos/fases que
desaparecen al calcular |amplitud|².  La medida depende ÚNICAMENTE de θᵢ(S):

    P(xᵢ=0|S) = |σᵢ(S)·cos(θᵢ(S))|²  =  cos²(θᵢ(S))   ← σ² = 1
    P(xᵢ=1|S) = |e^{iφ}·sin(θᵢ(S))|²  =  sin²(θᵢ(S))   ← |e^{iφ}|² = 1

─────────────────────────────────────────────────────────
  Técnica de diseño: "Medir Primero"  (Measure-First)
─────────────────────────────────────────────────────────

Los qubits que serán medidos deben ocupar las PRIMERAS posiciones del circuito:

    Qubit 1:  sector S = ∅  →  θ₁(∅) = amp[0],  coste O(1).
              NO hay controles hacia atrás.

    Qubit 2:  sector S ⊆ {1}  →  a lo sumo 1 subset.  Coste O(1).

    Qubit k:  sector S ⊆ {1,…,k-1}.  Coste O(2^{k-1}) peor caso,
              O(k) sparse.

Si los qubits de interés están en posiciones finales (k > N/2), hay que
simular todos los qubits anteriores solo para construir S,  gastando trabajo
en qubits que no serán medidos.  Reordenando el circuito para poner los
qubits de interés al inicio se elimina este overhead: la función sample()
admite el parámetro n_qubits para aprovechar exactamente esta propiedad.

─────────────────────────────────────────────────────────
  Complejidades
─────────────────────────────────────────────────────────

    sample(nf, shots, n_qubits=k)   O(shots · k · 2^k)  peor caso
                                     O(shots · k)         estados sparse
    probs(nf)                        O(N · 2^N)
    marginal_prob(nf, i)             O(2^{i-1})  para qubit i
    prob_qubit1(nf)                  O(1)        (caso especial, qubit 1)

─────────────────────────────────────────────────────────
  API pública
─────────────────────────────────────────────────────────

    prob_qubit1(nf)             → (p0, p1) para qubit 1,  O(1)
    prob_conditional(nf, i, S)  → (p0, p1) dado sector S
    marginal_prob(nf, i)        → (p0, p1) marginalizando qubits 1..i-1
    sample(nf, shots, seed,     → list de tuplas de bits
           n_qubits)
    probs(nf)                   → dict[tuple[int,...], float]
    measure_qubit(state, i,     → (bit, estado_colapsado, prob)
                  rng, seed,      medida proyectiva del qubit i con colapso
                  outcome)        de la función de onda
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Optional

import numpy as np

from ._codec import decode
from ._engine import NormalFormData


# ─────────────────────────────────────────────────────────────────────────────
# Función interna: θᵢ(S) acumulado
# ─────────────────────────────────────────────────────────────────────────────

def _theta_i(nf: NormalFormData, i: int, S: frozenset) -> float:
    """
    θᵢ(S) acumulado para el qubit i dado el sector activo S.

    θᵢ(S) = θ_{∅,i} + Σ_{∅≠T⊆S} θ_{T,i}

    Usa aritmética Python int (igual que angle_sum_int) para evitar
    desbordamiento de int32 en la acumulación de deltas.

    Args:
        nf  : NormalFormData
        i   : índice de qubit, base 1  (1 ≤ i ≤ N)
        S   : frozenset de índices j < i con xⱼ = 1

    Returns:
        θᵢ(S) en radianes.  Invariante: resultado ∈ [0, π/2].
    """
    total: int = int(nf.amp[i - 1])          # base θ_{∅,i}
    if S:
        s_sorted = sorted(S)
        for r in range(1, len(s_sorted) + 1):
            for T_tuple in combinations(s_sorted, r):
                key = (frozenset(T_tuple), i)
                delta = nf.ent_amp.get(key, 0)
                if delta:
                    total += int(delta)
    return decode(total)


# ─────────────────────────────────────────────────────────────────────────────
# API pública
# ─────────────────────────────────────────────────────────────────────────────

def prob_qubit1(nf: NormalFormData) -> tuple[float, float]:
    """
    P(x₁=0) y P(x₁=1) para el primer qubit.  Coste O(1).

    El qubit 1 no tiene controles hacia atrás: su sector siempre es S = ∅,
    por lo que θ₁ = amp[0] exactamente, sin necesidad de recorrer ent_amp.

    Returns:
        (p0, p1)  con  p0 + p1 = 1.0
    """
    theta = decode(int(nf.amp[0]))
    c = math.cos(theta)
    s = math.sin(theta)
    return c * c, s * s


def prob_conditional(
    nf: NormalFormData,
    i: int,
    S: frozenset,
) -> tuple[float, float]:
    """
    P(xᵢ=0 | S) y P(xᵢ=1 | S) para el qubit i dado el sector S.

    S debe contener exactamente los índices j < i donde xⱼ = 1.
    Los signos (sector_sign, ent_phase) no afectan a las probabilidades.

    Args:
        nf : NormalFormData
        i  : índice de qubit, base 1
        S  : frozenset de índices activos anteriores a i

    Returns:
        (p0, p1)  con  p0 + p1 = 1.0

    Complexity: O(2^|S|)  peor caso, O(sparse_entries) en práctica.
    """
    theta = _theta_i(nf, i, S)
    c = math.cos(theta)
    s = math.sin(theta)
    return c * c, s * s


def marginal_prob(
    nf: NormalFormData,
    i: int,
) -> tuple[float, float]:
    """
    P(xᵢ=0) y P(xᵢ=1) marginalizando sobre todos los resultados de qubits 1..i-1.

    Para i=1 el coste es O(1).
    Para i=k el coste es O(2^{k-1}) — se enumeran los 2^{k-1} sectores posibles
    y se pondera cada P(xᵢ|S) por la probabilidad de alcanzar ese sector.

    Args:
        nf : NormalFormData
        i  : índice de qubit, base 1  (1 ≤ i ≤ N)

    Returns:
        (p0, p1)  probabilidades marginales, p0 + p1 = 1.0
    """
    if i == 1:
        return prob_qubit1(nf)

    # Enumerar los 2^{i-1} posibles resultados de qubits 1..i-1
    n_prev = i - 1
    p0_total = 0.0
    p1_total = 0.0

    for mask in range(1 << n_prev):
        # Construir sector y probabilidad de alcanzarlo
        S = frozenset()
        prob_sector = 1.0

        for idx in range(n_prev):          # qubits 1..i-1, indexados 0..i-2
            j = idx + 1                    # índice base-1 del qubit anterior
            bit_j = (mask >> idx) & 1
            p0_j, p1_j = prob_conditional(nf, j, S)
            prob_sector *= p1_j if bit_j else p0_j
            if bit_j:
                S = S | {j}

        # P(xᵢ | S) ponderada por P(S)
        p0_i, p1_i = prob_conditional(nf, i, S)
        p0_total += prob_sector * p0_i
        p1_total += prob_sector * p1_i

    return p0_total, p1_total


def sample(
    nf: NormalFormData,
    shots: int = 1,
    seed: Optional[int] = None,
    n_qubits: Optional[int] = None,
) -> list[tuple[int, ...]]:
    """
    Muestrea resultados de medida desde el estado NF.

    Aprovecha la factorización NF para un muestreo secuencial exacto: cada
    qubit se muestrea en O(1) amortizado dado el sector S construido por los
    qubits anteriores.

    Args:
        nf       : NormalFormData
        shots    : número de muestras independientes
        seed     : semilla del generador aleatorio (reproducibilidad)
        n_qubits : si se especifica, mide solo los primeros n_qubits qubits
                   y no simula el resto (técnica "Medir Primero").

    Returns:
        Lista de tuplas de bits, una por shot.
        Cada tupla tiene longitud n_qubits (o nf.N si no se especifica).
        bits[0] = x₁,  bits[1] = x₂,  …

    Complexity:
        O(shots · k · |S_max|)  donde k = n_qubits, |S_max| ≤ k-1.
        O(shots · k)            para estados de producto o sparse.

    Técnica "Medir Primero":
        sample(nf, shots, n_qubits=k) mide solo los k primeros qubits.
        Si el circuito coloca los qubits de interés en las primeras k
        posiciones, no se simula ningún qubit adicional, y el coste total
        es O(shots · k) independientemente de N.
    """
    k = n_qubits if n_qubits is not None else nf.N
    if k < 1 or k > nf.N:
        raise ValueError(f"n_qubits debe ser 1..{nf.N}, recibido {k}")

    rng = np.random.default_rng(seed)
    results: list[tuple[int, ...]] = []

    for _ in range(shots):
        S: frozenset = frozenset()
        bits: list[int] = []

        for i in range(1, k + 1):
            _, p1 = prob_conditional(nf, i, S)
            # Muestrear con numpy rng (más rápido que random.random para lotes)
            bit = 1 if rng.random() < p1 else 0
            bits.append(bit)
            if bit:
                S = S | {i}

        results.append(tuple(bits))

    return results


def _nfd(state) -> NormalFormData:
    """Extrae NormalFormData de un NormalForm o lo devuelve tal cual."""
    return state._data if hasattr(state, "_data") else state


# ─────────────────────────────────────────────────────────────────────────────
# Funciones de alto nivel (aceptan NormalForm o NormalFormData)
# ─────────────────────────────────────────────────────────────────────────────

def expectation_z(state, i: int) -> float:
    """
    Valor esperado del operador de Pauli Z sobre el qubit i.

        ⟨Z_i⟩ = P(x_i=0) − P(x_i=1)

    Rango: [−1, +1].
      +1  →  qubit en |0⟩  con certeza
      −1  →  qubit en |1⟩  con certeza
       0  →  superposición equiprobable (p.ej. Bell state)

    Nota: P(x_i=1) = (1 − ⟨Z_i⟩) / 2.

    Args:
        state : NormalForm o NormalFormData
        i     : índice de qubit, base 1

    Returns:
        float en [−1, +1].

    Complexity: O(2^{i-1}) — marginaliza sobre qubits anteriores.
    """
    nf = _nfd(state)
    p0, p1 = marginal_prob(nf, i)
    return p0 - p1


def top_k(state, k: int) -> list:
    """
    Los k estados base más probables, en orden descendente de probabilidad.

    Args:
        state : NormalForm o NormalFormData
        k     : número máximo de estados a devolver

    Returns:
        Lista de (bitstring, probabilidad).
        Ejemplo: [('00', 0.5), ('11', 0.5)]

    Complexity: O(N · 2^N).
    """
    nf = _nfd(state)
    all_probs = probs(nf)
    items = [
        ("".join(map(str, bits)), p)
        for bits, p in all_probs.items()
        if p > 1e-12
    ]
    items.sort(key=lambda x: -x[1])
    return items[:k]


def counts(state, shots: int = 1024, seed=None) -> dict:
    """
    Muestrea `shots` medidas y devuelve el conteo de cada resultado.

    Args:
        state : NormalForm o NormalFormData
        shots : número de disparos
        seed  : semilla aleatoria (reproducibilidad)

    Returns:
        dict {bitstring: count} ordenado lexicográficamente.
        Ejemplo: {'00': 512, '11': 488}

    Complexity: O(shots · N).
    """
    nf = _nfd(state)
    result: dict = {}
    for bits in sample(nf, shots=shots, seed=seed):
        bs = "".join(map(str, bits))
        result[bs] = result.get(bs, 0) + 1
    return dict(sorted(result.items()))


def probs(nf: NormalFormData) -> dict[tuple[int, ...], float]:
    """
    Distribución de probabilidad completa sobre los 2^N estados base.

    Construye P(x₁,…,xₙ) = ∏ P(xᵢ | Sᵢ) para todos los bitstrings.
    Solo se incluyen estados con probabilidad > 0.

    Returns:
        dict que mapea tuplas de bits → probabilidad.
        Las tuplas tienen longitud N:  bits[0]=x₁, bits[1]=x₂, …

    Complexity: O(N · 2^N).
    """
    N = nf.N
    result: dict[tuple[int, ...], float] = {}

    for mask in range(1 << N):
        # Descomponer mask en bits: bit 0 = qubit 1 (LSB primero)
        S: frozenset = frozenset()
        p = 1.0
        bits_list: list[int] = []

        for i in range(1, N + 1):
            bit = (mask >> (i - 1)) & 1
            bits_list.append(bit)
            p0, p1 = prob_conditional(nf, i, S)
            p *= p1 if bit else p0
            if bit:
                S = S | {i}

        if p > 0.0:
            result[tuple(bits_list)] = p

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Medida proyectiva con colapso de la función de onda
# ─────────────────────────────────────────────────────────────────────────────
#
# measure_qubit(state, i) mide el qubit i en la base computacional:
#
#   1. Calcula P(xᵢ=1) (probabilidad marginal, regla de Born).
#   2. Elige el resultado b ∈ {0,1} al azar con esa probabilidad.
#   3. Colapsa el estado:   |Ψ'⟩ = Π_b |Ψ⟩ / √P(b),   Π_b = |b⟩⟨b|_i
#
# El colapso se calcula sobre la forma normal, sin reconstruir el statevector
# de los N qubits.  Hay dos caminos:
#
#   · Camino rápido (θᵢ no depende de qubits anteriores: no hay ent_amp[(T,i)]).
#     P(xᵢ=b | S) es la misma en todos los sectores S, de modo que el colapso
#     NO altera los qubits 1..i-1.  Solo cambian:
#       - qubit i:  θᵢ ← 0 (b=0) ó π/2 (b=1).  Si b=0 se conservan los signos
#                   σᵢ(S) (sector_sign) y se eliminan las fases de |1⟩; si b=1
#                   se conservan las fases φᵢ(S) y se eliminan los signos de |0⟩.
#                   Esos signos/fases condicionados son fases relativas reales
#                   entre los sectores de los qubits anteriores y deben mantenerse.
#       - qubits j>i: cada entrada diferencial (T, j) con i ∈ T
#                   · b=0 → nunca se activa: se elimina.
#                   · b=1 → se activa siempre que T∖{i} ⊆ S: se acumula en la
#                           entrada (T∖{i}, j)  (suma para θ y φ, XOR para σ).
#     Coste: O(nº de entradas dispersas).  Exacto.
#
#   · Camino general (θᵢ depende de qubits anteriores).  Medir i reescala la
#     distribución de los qubits anteriores (P'(S) ∝ P(S)·P(b|S)), lo que
#     modifica sus ángulos.  Se extrae la componente conexa Q del qubit i,
#     se construye su statevector (2^|Q|), se proyecta, se renormaliza y se
#     vuelve a extraer la forma normal.  Coste O(|Q|·2^|Q|), igual que la
#     aplicación de una puerta sobre esa componente.  Exacto.
#
# Tras la medida, el qubit i queda en un estado base y desentrelazado en
# amplitud del resto (puede conservar fases condicionadas, que son fases
# relativas del resto del sistema).

from ._codec import SCALE
from ._engine import _build_state_data, _extract_nfN_from_statevec

_PERIOD = 2 * SCALE
_HALF_PI_ENC = SCALE // 2          # encode(π/2), exacto


def _wadd(a, b) -> int:
    """Suma circular de dos ángulos codificados (módulo 2π), resultado en int32."""
    n = int(a) + int(b)
    return ((n + SCALE) % _PERIOD) - SCALE


def _dict_add(dct: dict, key, val: int) -> None:
    """dct[key] += val (circular); elimina la entrada si queda a 0."""
    new = _wadd(dct.get(key, 0), val)
    if new == 0:
        dct.pop(key, None)
    else:
        dct[key] = np.int32(new)


def _component_of(nf: NormalFormData, i: int) -> list:
    """
    Qubits conectados con i a través de CUALQUIER entrada condicionada
    (ent_amp, ent_phase o sector_sign).  Garantiza que toda entrada (T, j)
    con j en la componente tiene T contenido en ella.
    """
    parent = list(range(nf.N + 1))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for dct in (nf.ent_amp, nf.ent_phase, nf.sector_sign):
        for (S, j) in dct:
            for s in S:
                ra, rb = find(s), find(j)
                if ra != rb:
                    parent[ra] = rb
    root = find(i)
    return [q for q in range(1, nf.N + 1) if find(q) == root]


def _collapse_fast(nf: NormalFormData, i: int, b: int) -> NormalFormData:
    """Camino rápido: θᵢ independiente del sector.  Ver comentario de cabecera."""
    d = nf.copy()

    # Qubit i → |b⟩, conservando las fases relativas condicionadas que sobreviven
    if b == 0:
        d.amp[i - 1] = 0
        d.phase[i - 1] = 0
        for key in [k for k in d.ent_phase if k[1] == i]:
            del d.ent_phase[key]
    else:
        d.amp[i - 1] = _HALF_PI_ENC
        for key in [k for k in d.sector_sign if k[1] == i]:
            del d.sector_sign[key]

    # Qubits posteriores: condicionar sobre xᵢ = b
    for name in ("ent_amp", "ent_phase", "sector_sign"):
        dct = getattr(d, name)
        moved = [(k, dct.pop(k)) for k in list(dct) if i in k[0]]
        if b == 0:
            continue
        for (T, j), val in moved:
            T2 = T - {i}
            if name == "sector_sign":
                key = (T2, j)
                if key in dct:
                    del dct[key]            # (−1)·(−1) = +1  → XOR
                else:
                    dct[key] = -1
            elif not T2:                    # pasa a la base θ_{∅,j} / φ_{∅,j}
                base = d.amp if name == "ent_amp" else d.phase
                base[j - 1] = _wadd(base[j - 1], val)
            else:
                _dict_add(dct, (T2, j), val)
    return d


def _block(nf: NormalFormData, Q: list) -> NormalFormData:
    """Extrae la sub-forma normal de los qubits Q (ordenados), reindexada 1..|Q|."""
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


def _merge(nf: NormalFormData, Q: list, loc: NormalFormData) -> NormalFormData:
    """Sustituye en nf los parámetros de los qubits Q por los del bloque loc."""
    d = nf.copy()
    Qs = set(Q)
    for l, g in enumerate(Q):
        d.amp[g - 1] = loc.amp[l]
        d.phase[g - 1] = loc.phase[l]
    for name in ("ent_amp", "ent_phase", "sector_sign"):
        dct = getattr(d, name)
        for key in [k for k in dct if k[1] in Qs]:
            del dct[key]
        for (S, j), v in getattr(loc, name).items():
            dct[(frozenset(Q[s - 1] for s in S), Q[j - 1])] = v
    return d


def _wrap_like(state, nf_new: NormalFormData):
    """Devuelve un NormalForm si la entrada lo era; NormalFormData en otro caso."""
    if hasattr(state, "_data"):
        return type(state)(nf_new.N, nf_new)
    return nf_new


def measure_qubit(state, i: int, rng=None, seed: Optional[int] = None,
                  outcome: Optional[int] = None):
    """
    Mide el qubit i en la base computacional y colapsa la función de onda.

    Args:
        state   : NormalForm o NormalFormData
        i       : qubit a medir, base 1  (1 ≤ i ≤ N)
        rng     : np.random.Generator (opcional).  Úsalo para encadenar
                  medidas con una única fuente de aleatoriedad.
        seed    : semilla, si no se pasa rng (reproducibilidad).
        outcome : si se indica (0 ó 1), fuerza ese resultado (post-selección).
                  Lanza ValueError si su probabilidad es nula.

    Returns:
        (bit, new_state, prob)
          bit       : resultado de la medida (0 ó 1)
          new_state : estado colapsado y normalizado, del mismo tipo que state
          prob      : probabilidad con la que se obtuvo ese resultado

    El estado de entrada no se modifica (mismo convenio que apply_ry/apply_rz).

    Complejidad:
        O(entradas dispersas)   si θᵢ no depende de qubits anteriores
        O(|Q| · 2^|Q|)          en otro caso; Q = componente conexa de i
    """
    nf = _nfd(state)
    N = nf.N
    if not (1 <= i <= N):
        raise ValueError(f"qubit {i} fuera de rango [1,{N}]")
    if outcome not in (None, 0, 1):
        raise ValueError("outcome debe ser None, 0 ó 1")
    if rng is None:
        rng = np.random.default_rng(seed)

    theta_dep = any(j == i and S for (S, j) in nf.ent_amp)

    if not theta_dep:
        # ── Camino rápido ────────────────────────────────────────────────────
        s = math.sin(decode(int(nf.amp[i - 1])))
        p1 = min(max(s * s, 0.0), 1.0)
        b = outcome if outcome is not None else int(rng.random() < p1)
        prob = p1 if b else 1.0 - p1
        if prob <= 1e-15:
            raise ValueError(f"El resultado {b} del qubit {i} tiene probabilidad 0")
        return b, _wrap_like(state, _collapse_fast(nf, i, b)), prob

    # ── Camino general: bloque de la componente conexa ───────────────────────
    Q = _component_of(nf, i)
    loc = _block(nf, Q)
    nQ = len(Q)
    i_l = Q.index(i) + 1

    v = np.asarray(_build_state_data(loc))
    bit_i = (np.arange(1 << nQ) >> (nQ - i_l)) & 1
    pv = np.abs(v) ** 2
    p1 = float(pv[bit_i == 1].sum() / pv.sum())
    p1 = min(max(p1, 0.0), 1.0)
    b = outcome if outcome is not None else int(rng.random() < p1)
    prob = p1 if b else 1.0 - p1
    if prob <= 1e-15:
        raise ValueError(f"El resultado {b} del qubit {i} tiene probabilidad 0")

    v_new = np.where(bit_i == b, v, 0).astype(v.dtype)
    v_new = v_new / math.sqrt(float(np.sum(np.abs(v_new) ** 2)))
    v_new[np.abs(v_new) < 1e-14] = 0.0          # evita ceros con signo (−0)

    loc_new = _extract_nfN_from_statevec(v_new)
    return b, _wrap_like(state, _merge(nf, Q, loc_new)), prob
