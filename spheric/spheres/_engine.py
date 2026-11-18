"""
spheres/_engine.py
==================

Motor interno (arquitectura int32) — Spheric QSimov NF.

─────────────────────────────────────────────────────────
  Forma Normal (NF) — modelo completo
─────────────────────────────────────────────────────────

Estado puro de N qubits como producto de funciones de esfera condicionadas:

    Ψ(x₁,…,xₙ) = ∏_{i=1}^{N}  f_i(xᵢ | x₁,…,x_{i-1})

donde el sector activo S = {j : xⱼ=1, j<i} determina la función de esfera:

    f_i(xᵢ|S)  =  σᵢ(S) · cos(θᵢ(S)) |0⟩  +  e^{iφᵢ(S)} · sin(θᵢ(S)) |1⟩

La factorización es EXACTA (no aproximada) para cualquier estado puro de N qubits.

Parámetros de la NF (acumulados = suma de diferenciales sparse):

    θᵢ(S)  =  θ_{∅,i} + Σ_{∅≠T⊆S} θ_{T,i}      (amplitud condicionada)
    φᵢ(S)  =  φ_{∅,i} + Σ_{∅≠T⊆S} δ_{T,i}       (fase condicionada)
    σᵢ(S)  ∈  {+1, −1},   default = +1            (signo del componente |0⟩)

Invariante principal:  θᵢ(S) ∈ [0, π/2]  para todo i ∈ {1,…,N} y todo S.

─────────────────────────────────────────────────────────
  Codificación int32
─────────────────────────────────────────────────────────

    encode(α) = round(α · SCALE / π),    SCALE = 2^31
    decode(n) = n · π / SCALE

Rango representable: (−π, +π].  Resolución ≈ 1.46 × 10⁻⁹ rad.
Valor especial:  encode(±π) = ±SCALE  (e^{iπ} = e^{-iπ} = −1).

Aritmética: sumas de ángulos en Python int (sin overflow int32);
conversión a float64 únicamente al evaluar cos/sin.

─────────────────────────────────────────────────────────
  Almacenamiento en NormalFormData
─────────────────────────────────────────────────────────

  amp[i-1]              encode(θ_{∅,i})     — amplitud base, qubit i
  phase[i-1]            encode(φ_{∅,i})     — fase base, qubit i
  ent_amp[(S, i)]       encode(θ_{S,i})     — delta de amplitud (sparse)
  ent_phase[(S, i)]     encode(δ_{S,i})     — delta de fase (sparse)
  sector_sign[(S, i)]   -1                  — σ = −1 en sector S para qubit i

Todos los dicts son sparse:
  · ausencia en ent_amp/ent_phase  ↔  valor cero
  · ausencia en sector_sign        ↔  σ = +1

─────────────────────────────────────────────────────────
  Mecanismos de signo — ⚠ ACTUALIZACIÓN BIDIRECCIONAL ⚠
─────────────────────────────────────────────────────────

Existen DOS campos independientes que codifican signos negativos en el
último qubit (i = N) cuando el statevec de entrada es real.
Ambos se generan en _extract_nfN_from_statevec y se consumen en
_build_state_data.  Deben tratarse SIEMPRE de forma conjunta.

  1. sector_sign[(S, N)] = -1
       Origen:  v0[p] < 0  (amplitud |0⟩ negativa en sector p del statevec).
       Efecto:  σ_N(S) = −1  →  niega SOLO el componente |0⟩.
       Objetivo: garantizar θ_N(S) ∈ [0, π/2] cuando cos(θ) < 0 en el statevec.

  2. ent_phase[(S, N)] = encode(±π)        [PI_NEG_ENC = int(-SCALE)]
       Origen:  v1[p] < 0  (amplitud |1⟩ negativa en sector p del statevec).
       Efecto:  e^{iπ}·sin(θ) = −sin(θ)  →  niega SOLO el componente |1⟩.
       Nota:    encode(−π) = −SCALE es válido en int32 (= INT32_MIN exacto).
                e^{i(−π)} = e^{iπ} = −1, mismo efecto físico.

  Ambos pueden estar activos simultáneamente en el mismo sector S cuando
  la amplitud |0⟩ Y la amplitud |1⟩ del statevec son negativas en ese sector.
  Los cuatro casos posibles para el par (v0[p], v1[p]):

        v0 > 0, v1 > 0  →  normal, sin marcas
        v0 < 0, v1 > 0  →  sector_sign[(S,N)] = -1
        v0 > 0, v1 < 0  →  ent_phase[(S,N)]  = PI_NEG_ENC
        v0 < 0, v1 < 0  →  AMBOS: sector_sign y ent_phase activos

  ⚠ PARA FUTUROS MODIFICADORES:
    · Cualquier código que lea o escriba sector_sign[(S,N)] o
      ent_phase[(S,N)] para el último qubit debe revisar LOS DOS CAMPOS
      de forma atómica.  Actualizarlos por separado produce un statevec
      incorrecto sin error numérico detectable.
    · Punto de GENERACIÓN: _extract_nfN_from_statevec (bloque real, i==N).
    · Punto de CONSUMO:    _build_state_data (bucle factor, i==N).
    · Test de referencia:  test_sector_sign.py EP-7, EP-8, EP-9 y
                           test_exact_Nq.py Round-trip N=4/5.

─────────────────────────────────────────────────────────
  API principal
─────────────────────────────────────────────────────────

  NormalFormData            — dataclass central (ver docstring de la clase)
  zero_data(N)              — estado |0…0⟩
  build_state               — statevec desde NF (float64 o complex128)
  _build_state_data         — implementación vectorizada O(N·2^N)
  _extract_nfN_from_statevec — NF exacta desde statevec, O(N·2^N)
  apply_gate                — CRy con despacho al fast path adecuado
  _apply_gate_1q_exact      — fast path exacto 1 qubit    (residual = 0)
  _apply_gate_2q_exact      — fast path exacto 1–2 qubits (residual = 0)
  _apply_gate_nq_exact      — fast path exacto N qubits   (residual = 0)
  apply_Rz                  — R_z(φ): O(1), actualiza solo phase[k]

─────────────────────────────────────────────────────────
  Complejidades
─────────────────────────────────────────────────────────

  build_state / _extract_nfN_from_statevec   O(N · 2^N)
  _apply_gate_*q_exact                       O(nQ · 2^nQ),  nQ = |bloque|
  apply_Rz                                   O(1)
  Entradas ent_amp / ent_phase               O(2^N) máximo (sparse en práctica)

─────────────────────────────────────────────────────────
  Reglas del polo
─────────────────────────────────────────────────────────

  Amplitud: encode(θ) == 0  →  no se almacena en ent_amp (sparse).
  Fase:     encode(δ) == 0  →  no se almacena en ent_phase (sparse).
  Signo:    σ = +1          →  no se almacena en sector_sign (sparse).
"""

from __future__ import annotations

import math
import numpy as np
from itertools import combinations
from dataclasses import dataclass, field
from typing import Optional

from ._codec import encode, decode, encode_arr, decode_arr, SCALE


# ─────────────────────────────────────────────────────────────────────────────
# Estructura de datos
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class NormalFormData:
    """
    Estado puro de N qubits en Forma Normal (NF) de Spheric QSimov.

    Modelo completo
    ---------------
    Ψ(x) = ∏ f_i(xᵢ|S),  S = {j<i : xⱼ=1}

    f_i(xᵢ|S) = σᵢ(S) · cos(θᵢ(S)) |0⟩  +  e^{iφᵢ(S)} · sin(θᵢ(S)) |1⟩

    Invariante:  θᵢ(S) ∈ [0, π/2]  para todo i, S.

    Campos
    ------
    N           : número de qubits
    amp         : ndarray (N,) int32   — encode(θ_{∅,i}),  amplitud base
    phase       : ndarray (N,) int32   — encode(φ_{∅,i}),  fase base
    ent_amp     : {(frozenset(S), i): int32}  — deltas de amplitud (sparse)
    ent_phase   : {(frozenset(S), i): int32}  — deltas de fase (sparse)
                  ⚠ Valor especial encode(±π) = ±SCALE  →  e^{iπ}·sin = −sin
                  Se usa para el signo negativo del componente |1⟩ del
                  último qubit cuando el statevec real tiene v1[p] < 0.
    sector_sign : {(frozenset(S), i): -1}     — signo del componente |0⟩ (sparse)
                  σᵢ(S) = −1 cuando el statevec real tiene v0[p] < 0.
                  Garantiza θ ∈ [0, π/2] estricto.  Ausencia = σ = +1.

    ⚠ Acoplamiento de signos (último qubit, modo real)
    ---------------------------------------------------
    sector_sign[(S,N)] y ent_phase[(S,N)]=encode(±π) son los DOS mecanismos
    de signo del último qubit.  Son independientes entre sí (afectan a
    |0⟩ y |1⟩ respectivamente) pero se generan y consumen siempre juntos.
    Ver el módulo docstring («Mecanismos de signo») para la tabla de casos
    y la advertencia de modificación atómica.
    """
    N: int
    amp: np.ndarray                     # shape (N,), dtype int32
    phase: np.ndarray                   # shape (N,), dtype int32
    ent_amp: dict = field(default_factory=dict)
    ent_phase: dict = field(default_factory=dict)
    sector_sign: dict = field(default_factory=dict)   # {(S, i): -1}

    def copy(self) -> "NormalFormData":
        return NormalFormData(
            N=self.N,
            amp=self.amp.copy(),
            phase=self.phase.copy(),
            ent_amp=dict(self.ent_amp),
            ent_phase=dict(self.ent_phase),
            sector_sign=dict(self.sector_sign),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Construcción de NormalFormData
# ─────────────────────────────────────────────────────────────────────────────

def zero_data(N: int) -> NormalFormData:
    """Estado |0...0⟩: amp = 0, phase = 0, sin entrelazamiento."""
    return NormalFormData(
        N=N,
        amp=np.zeros(N, dtype=np.int32),
        phase=np.zeros(N, dtype=np.int32),
    )


def product_data(N: int, half_angles: list) -> NormalFormData:
    """
    Estado producto con ángulos individuales half_angles[i] = θ_{∅,i+1}.
    Cada qubit i en cos(θ)|0⟩ + sin(θ)|1⟩.
    """
    return NormalFormData(
        N=N,
        amp=encode_arr(half_angles),
        phase=np.zeros(N, dtype=np.int32),
    )


def random_data(N: int, rng=None) -> NormalFormData:
    """Estado producto aleatorio (sin entrelazamiento)."""
    rng = rng or np.random.default_rng()
    angles = rng.uniform(0.0, np.pi, size=N)
    return product_data(N, angles)


# ─────────────────────────────────────────────────────────────────────────────
# Conversión entre dict-legacy y NormalFormData
# ─────────────────────────────────────────────────────────────────────────────

def data_to_dict(d: NormalFormData) -> dict:
    """
    Convierte NormalFormData al dict {(frozenset(S), i): float} (legacy).
    Útil para interoperabilidad con código antiguo.
    """
    theta = {}
    for i in range(1, d.N + 1):
        theta[(frozenset(), i)] = decode(d.amp[i - 1])
        for r in range(1, i):
            for S in combinations(range(1, i), r):
                key = (frozenset(S), i)
                v = d.ent_amp.get(key, np.int32(0))
                theta[key] = decode(v)
    return theta


def dict_to_data(N: int, theta: dict) -> NormalFormData:
    """
    Convierte el dict legacy {(frozenset(S), i): float} a NormalFormData.
    """
    amp = np.zeros(N, dtype=np.int32)
    ent_amp = {}
    for i in range(1, N + 1):
        amp[i - 1] = encode(theta.get((frozenset(), i), 0.0))
        for r in range(1, i):
            for S in combinations(range(1, i), r):
                key = (frozenset(S), i)
                v = encode(theta.get(key, 0.0))
                if v != 0:
                    ent_amp[key] = v
    return NormalFormData(
        N=N,
        amp=amp,
        phase=np.zeros(N, dtype=np.int32),
        ent_amp=ent_amp,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Evaluación del argumento arg_i(x)
# ─────────────────────────────────────────────────────────────────────────────

def _arg_i(d: NormalFormData, i: int, bits: list) -> float:
    """
    Evalúa arg_i(x) = θ_{∅,i} + Σ_{activos S} θ_{S,i}.
    Suma en aritmética de int Python, convierte a float64 al final.
    """
    total: int = int(d.amp[i - 1])
    for r in range(1, i):
        for S in combinations(range(1, i), r):
            if all(bits[q - 1] == 1 for q in S):
                key = (frozenset(S), i)
                v = d.ent_amp.get(key)
                if v is not None:
                    total += int(v)
    return total * (np.pi / SCALE)


# ─────────────────────────────────────────────────────────────────────────────
# build_state
# ─────────────────────────────────────────────────────────────────────────────

def build_state(N: int, theta: dict | NormalFormData) -> np.ndarray:
    """
    Construye el vector de amplitudes (2^N reales) desde la forma normal.

    Acepta tanto NormalFormData (nueva arquitectura) como el dict legacy
    {(frozenset(S), i): float} (para compatibilidad con extract_theta interno).
    """
    if isinstance(theta, NormalFormData):
        return _build_state_data(theta)
    else:
        return _build_state_dict(N, theta)


def _build_state_data(d: NormalFormData) -> np.ndarray:
    """
    Vectorizado O(N·2^N): evaluación directa de la NormalForm → statevec.

    Si hay fases activas (d.phase ≠ 0 o d.ent_phase ≠ {}), devuelve
    complex128 y aplica e^{iφ_i(S)} al factor sin cuando bit_i=1.
    En caso contrario devuelve float64 (fast path real).

    factor_i(x) = cos(arg_i(p))              si bit_i=0
                = e^{iφ_i(p)} sin(arg_i(p))  si bit_i=1
    """
    N = d.N
    n = 1 << N
    POS = np.pi / SCALE

    has_phase = bool(np.any(d.phase != 0) or d.ent_phase)
    dtype     = np.complex128 if has_phase else np.float64

    amps    = np.ones(n, dtype=dtype)
    indices = np.arange(n, dtype=np.int64)

    # Precalcular máscara de sector_sign para cada qubit i.
    # Fase 1: acumular paridades (XOR) de las entradas diferenciales.
    # Fase 2: forward XOR butterfly → paridad acumulada por sector.
    # Fase 3: convertir parity → sign (+1/-1) float.
    _ssign_by_qubit: list = [None] * (N + 1)   # índice 1..N
    for (S, qi), sval in d.sector_sign.items():
        n_bits_qi = qi - 1
        n_sec_qi  = 1 << n_bits_qi
        if _ssign_by_qubit[qi] is None:
            _ssign_by_qubit[qi] = np.zeros(n_sec_qi, dtype=np.int8)
        p = 0
        for k in range(n_bits_qi):
            if (qi - 1 - k) in S:
                p |= (1 << k)
        _ssign_by_qubit[qi][p] ^= 1   # XOR acumular paridad diferencial
    # Forward XOR butterfly: convierte deltas en acumulados, luego a ±1 float
    for qi in range(1, N + 1):
        if _ssign_by_qubit[qi] is not None:
            n_bits_qi = qi - 1
            parity = _ssign_by_qubit[qi]
            for k in range(n_bits_qi):
                stride = 1 << k
                t = parity.reshape(-1, stride << 1)
                t[:, stride:] ^= t[:, :stride]
            _ssign_by_qubit[qi] = np.where(parity == 0, 1.0, -1.0)

    for i in range(1, N + 1):
        n_bits    = i - 1
        n_sectors = 1 << n_bits

        # ── θ_i(S): theta_arr[p] ─────────────────────────────────────────────
        theta_arr = np.zeros(n_sectors, dtype=np.float64)
        theta_arr[0] = int(d.amp[i - 1]) * POS
        for (S, qi), ev in d.ent_amp.items():
            if qi != i or not S:
                continue
            p = 0
            for k in range(n_bits):
                if (i - 1 - k) in S:
                    p |= (1 << k)
            theta_arr[p] += int(ev) * POS

        # ── Forward SOS butterfly → arg_arr[p] = Σ_{q⊆p} theta_arr[q] ──────
        arg_arr = theta_arr.copy()
        for k in range(n_bits):
            stride = 1 << k
            t = arg_arr.reshape(-1, stride << 1)
            t[:, stride:] += t[:, :stride]

        # ── φ_i(S): phi_arr[p] (solo si hay fases) ───────────────────────────
        if has_phase:
            phi_arr = np.zeros(n_sectors, dtype=np.float64)
            phi_arr[0] = int(d.phase[i - 1]) * POS
            for (S, qi), ev in d.ent_phase.items():
                if qi != i or not S:
                    continue
                p = 0
                for k in range(n_bits):
                    if (i - 1 - k) in S:
                        p |= (1 << k)
                phi_arr[p] += int(ev) * POS
            phase_arg_arr = phi_arr.copy()
            for k in range(n_bits):
                stride = 1 << k
                t = phase_arg_arr.reshape(-1, stride << 1)
                t[:, stride:] += t[:, :stride]

        # ── Lookup y multiplicación ───────────────────────────────────────────
        if n_bits > 0:
            prefix = (indices >> (N - i + 1)) & (n_sectors - 1)
        else:
            prefix = np.zeros(n, dtype=np.int64)

        arg_x = arg_arr[prefix]
        bit_i = (indices >> (N - i)) & 1

        if has_phase:
            phi_x  = phase_arg_arr[prefix]
            factor = np.where(
                bit_i == 0,
                np.cos(arg_x).astype(np.complex128),
                np.exp(1j * phi_x) * np.sin(arg_x),
            )
        else:
            factor = np.where(bit_i == 0, np.cos(arg_x), np.sin(arg_x))

        # ── ⚠ Aplicar sector_sign (mecanismo 1/2) — SOLO componente |0⟩ ─────────
        # Semántica: σ·cos(θ)|0⟩ + e^{iφ}·sin(θ)|1⟩,  σ∈{+1,−1}.
        # El componente |1⟩ negativo queda capturado en ent_phase[±π] (mec. 2/2),
        # que ya fue aplicado en la fase factor = exp(iφ)·sin(θ) arriba.
        # ⚠ Ambos mecanismos deben estar presentes para reconstruir el estado
        #   correctamente.  Ver módulo docstring: «Mecanismos de signo».
        if _ssign_by_qubit[i] is not None:
            sign_x    = _ssign_by_qubit[i][prefix]          # +1 o -1 por sector
            sign_mask = np.where(bit_i == 0, sign_x, 1.0)  # solo |0⟩
            factor    = factor * sign_mask

        amps *= factor

    return amps


def _build_state_dict(N: int, theta: dict) -> np.ndarray:
    """Versión dict legacy — usada internamente por extract_theta."""
    amps = np.zeros(2 ** N)
    for x in range(2 ** N):
        bits = [(x >> (N - 1 - k)) & 1 for k in range(N)]
        amp = 1.0
        for i in range(1, N + 1):
            total = theta[(frozenset(), i)]
            for r in range(1, i):
                for S in combinations(range(1, i), r):
                    if all(bits[j - 1] == 1 for j in S):
                        total += theta.get((frozenset(S), i), 0.0)
            amp *= (np.sin(total) if bits[i - 1] == 1 else np.cos(total))
        amps[x] = amp
    return amps


# ─────────────────────────────────────────────────────────────────────────────
# Funciones zero_theta / default_theta (compatibilidad con state.py legacy)
# ─────────────────────────────────────────────────────────────────────────────

def zero_theta(N: int) -> dict:
    """Dict legacy para |0...0⟩."""
    theta = {}
    for i in range(1, N + 1):
        theta[(frozenset(), i)] = 0.0
        for r in range(1, i):
            for S in combinations(range(1, i), r):
                theta[(frozenset(S), i)] = 0.0
    return theta


def default_theta(N: int, rng=None) -> dict:
    """Dict legacy para estado producto aleatorio."""
    rng = rng or np.random.default_rng()
    theta = {(frozenset(), i): rng.uniform(0.0, np.pi) for i in range(1, N + 1)}
    for i in range(1, N + 1):
        for r in range(1, i):
            for S in combinations(range(1, i), r):
                theta[(frozenset(S), i)] = 0.0
    return theta


# ─────────────────────────────────────────────────────────────────────────────
# Matriz de puerta controlada (bloques pequeños, float64)
# ─────────────────────────────────────────────────────────────────────────────

def _controlled_Ry_matrix(n: int, target: int, controls: dict,
                           alpha: float) -> np.ndarray:
    """
    Matriz 2^n × 2^n de Ry(alpha) sobre `target` (1-indexado),
    controlada por `controls` = {qubit: 0|1}.
    Convención estándar: Ry(α) = [[cos(α/2), -sin(α/2)],
                                   [sin(α/2),  cos(α/2)]]
    """
    dim = 2 ** n
    M = np.eye(dim)
    c, s = np.cos(alpha / 2), np.sin(alpha / 2)

    def bits_of(idx): return [(idx >> (n - 1 - k)) & 1 for k in range(n)]
    def idx_of(bits):
        r = 0
        for b in bits: r = (r << 1) | b
        return r

    visited = set()
    for idx in range(dim):
        if idx in visited:
            continue
        bits = bits_of(idx)
        if all(bits[q - 1] == v for q, v in controls.items()):
            b0 = bits.copy(); b0[target - 1] = 0
            b1 = bits.copy(); b1[target - 1] = 1
            i0, i1 = idx_of(b0), idx_of(b1)
            M[i0, i0] = c;  M[i0, i1] = -s
            M[i1, i0] = s;  M[i1, i1] = c
            visited.add(i0); visited.add(i1)
    return M


# ─────────────────────────────────────────────────────────────────────────────
# Jacobiano analítico (float64 interno, para extract_theta)
# ─────────────────────────────────────────────────────────────────────────────

def _analytical_jacobian(theta: dict, N: int, keys: list):
    """
    Jacobiano analítico de build_state respecto a las claves `keys`.
    Trabaja sobre el dict float64 (formato interno de extract_theta).
    """
    DIM = 2 ** N
    amps = _build_state_dict(N, theta)

    def bits_of(idx): return [(idx >> (N - 1 - k)) & 1 for k in range(N)]

    # Pre-calcular arg_i(x) para todos los x e i
    args = np.zeros((DIM, N + 1))
    for x in range(DIM):
        bits = bits_of(x)
        for i in range(1, N + 1):
            a = theta[(frozenset(), i)]
            for r in range(1, i):
                for S in combinations(range(1, i), r):
                    if all(bits[q - 1] == 1 for q in S):
                        a += theta.get((frozenset(S), i), 0.0)
            args[x, i] = a

    J = np.zeros((DIM, len(keys)))
    for col, (S, i) in enumerate(keys):
        for x in range(DIM):
            bits = bits_of(x)
            # Solo contribuye si todos los controles de S están en |1⟩
            if not all(bits[q - 1] == 1 for q in S):
                continue
            a = args[x, i]
            if bits[i - 1] == 0:
                d_f_i = -np.sin(a)
                f_i   =  np.cos(a)
            else:
                d_f_i =  np.cos(a)
                f_i   =  np.sin(a)
            # J[x,col] = (∏_{j≠i} f_j) · d_f_i
            if abs(f_i) > 1e-10:
                J[x, col] = amps[x] * (d_f_i / f_i)
            else:
                # Producto directo (evita 0/0 en los polos)
                prod = 1.0
                for j in range(1, N + 1):
                    if j == i:
                        continue
                    a_j = args[x, j]
                    prod *= np.cos(a_j) if bits[j - 1] == 0 else np.sin(a_j)
                J[x, col] = prod * d_f_i
    return J, amps


# ─────────────────────────────────────────────────────────────────────────────
# extract_theta: Newton-LM en float64, devuelve NormalFormData
# ─────────────────────────────────────────────────────────────────────────────

def extract_theta(amps_target: np.ndarray, theta0: dict, N: int,
                  max_iter: int = 100, tol: float = 1e-12) -> tuple:
    """
    Dado un vector de amplitudes objetivo y un punto de referencia theta0
    (dict float64, estado antes de la puerta), resuelve
        build_state(theta) = amps_target
    por Newton amortiguado (Levenberg-Marquardt) con Jacobiano analítico.

    Devuelve (theta1: dict, residual: float).
    El dict theta1 tiene el mismo esquema que theta0 (todos los pares S,i).

    Ruta antigua (solo estados reales), usada por NormalForm.from_statevector;
    el núcleo de QSimov usa la extracción exacta por Möbius, miles de veces
    más rápida.  Los ángulos devueltos no se reducen a [0, π/2]: pueden dar
    varias vueltas, y encode() los envuelve módulo 2π.
    Línea futura, no prioritaria: restringir `keys` a las entradas existentes
    para una simulación aproximada con dispersión acotada (ver README,
    «Líneas futuras»).
    """
    keys = sorted(theta0.keys(), key=lambda k: (k[1], tuple(sorted(k[0]))))
    x = np.array([theta0[k] for k in keys])

    def f(xv):
        th = dict(zip(keys, xv))
        return _build_state_dict(N, th) - amps_target

    r = f(x)
    cost = r @ r
    lam = 1e-3

    for _ in range(max_iter):
        if np.max(np.abs(r)) < tol:
            break
        th = dict(zip(keys, x))
        J, _ = _analytical_jacobian(th, N, keys)
        JTJ = J.T @ J
        JTr = J.T @ r
        improved = False
        for _try in range(30):
            A = JTJ + lam * np.eye(len(x))
            step, *_ = np.linalg.lstsq(A, -JTr, rcond=None)
            x_new = x + step
            r_new = f(x_new)
            cost_new = r_new @ r_new
            if cost_new < cost:
                x, r, cost = x_new, r_new, cost_new
                lam = max(lam * 0.5, 1e-12)
                improved = True
                break
            else:
                lam *= 2.0
        if not improved:
            break

    theta1 = dict(zip(keys, x))
    residual = float(np.max(np.abs(f(x))))
    return theta1, residual


def _extract_to_data(amps_target: np.ndarray, ref_data: NormalFormData,
                      N: int) -> tuple:
    """
    Wrapper que llama a extract_theta (float64) y convierte el resultado
    a NormalFormData (int32), aplicando la regla del polo en entrelazamiento.

    Devuelve (NormalFormData, residual).
    """
    # Punto de partida: dict float64 completo (todos los pares S,i)
    theta0: dict = {}
    for i in range(1, N + 1):
        theta0[(frozenset(), i)] = decode(ref_data.amp[i - 1])
        for r in range(1, i):
            for S in combinations(range(1, i), r):
                key = (frozenset(S), i)
                v = ref_data.ent_amp.get(key, np.int32(0))
                theta0[key] = decode(v)

    theta1, residual = extract_theta(amps_target, theta0, N)

    # Reconstruir NormalFormData con int32
    amp_new = encode_arr([theta1[(frozenset(), i)] for i in range(1, N + 1)])
    ent_amp_new: dict = {}
    for i in range(1, N + 1):
        for r in range(1, i):
            for S in combinations(range(1, i), r):
                key = (frozenset(S), i)
                v = encode(theta1[key])
                # Sparsidad: solo almacenar si ≠ 0.
                # Regla del polo: si el ángulo de entrelazamiento en sí es 0
                # (la esfera controlada está en el polo) → no se almacena.
                # Esto es exactamente la condición v != 0.
                if v != 0:
                    ent_amp_new[key] = v

    return NormalFormData(
        N=N,
        amp=amp_new,
        phase=np.zeros(N, dtype=np.int32),
        ent_amp=ent_amp_new,
    ), residual


# ─────────────────────────────────────────────────────────────────────────────
# Grafo de entrelazamiento (Union-Find)
# ─────────────────────────────────────────────────────────────────────────────

def entanglement_components(theta, N: int, tol: float = 1e-9) -> list:
    """
    Componentes conexas del grafo de entrelazamiento.
    Acepta NormalFormData o dict legacy.
    Devuelve lista de listas de qubits (1-indexados).
    """
    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    if isinstance(theta, NormalFormData):
        for (S, i), v in theta.ent_amp.items():
            if S == frozenset() or v == 0:
                continue
            qubits = list(S) + [i]
            for a, b in zip(qubits, qubits[1:]):
                union(a - 1, b - 1)
        for (S, i), v in theta.ent_phase.items():   # las fases también crean entrelazamiento
            if S == frozenset() or v == 0:
                continue
            qubits = list(S) + [i]
            for a, b in zip(qubits, qubits[1:]):
                union(a - 1, b - 1)
        # Los signos condicionados σᵢ(S) también acoplan qubits (equivalen a
        # una fase π condicionada sobre |0⟩).  Si no se incluyen, un bloque
        # extraído puede contener entradas sector_sign con qubits fuera de él.
        for (S, i) in theta.sector_sign:
            if not S:
                continue
            qubits = list(S) + [i]
            for a, b in zip(qubits, qubits[1:]):
                union(a - 1, b - 1)
    else:
        # dict legacy
        for (S, i), v in theta.items():
            if S == frozenset() or abs(v) < tol:
                continue
            qubits = list(S) + [i]
            for a, b in zip(qubits, qubits[1:]):
                union(a - 1, b - 1)

    comps: dict = {}
    for q in range(N):
        r = find(q)
        comps.setdefault(r, []).append(q + 1)
    return list(comps.values())


# ─────────────────────────────────────────────────────────────────────────────
# apply_gate — función principal
# ─────────────────────────────────────────────────────────────────────────────

def apply_Rz(d: NormalFormData, target: int, phi: float,
             controls: dict = None) -> NormalFormData:
    """
    Aplica R_z(φ) sobre el qubit `target` (1-indexado), opcionalmente
    controlada por `controls`.

    Caso simple (controls vacío o None):
        Añade φ a la fase local φ_{∅,target}  →  O(1).

    Caso controlado (controls = {c1: 1, c2: 1, ...}, todos c_i < target):
        Solo actúa cuando todos los qubits de control están en |1⟩.
        Requiere DOS modificaciones O(1) en la NF para ser exacto:

          1. Modifica la fase del control de MAYOR índice (c_max) en el
             sector de los demás controles:
               - Si es el único control: phase[c_max-1] -= encode(φ/2)
               - Si hay más controles:   ent_phase[(S_otros, c_max)] -= encode(φ/2)
             Esto representa que Rz(φ)|0⟩_c = e^{-iφ/2}|0⟩_c multiplica
             todas las amplitudes con bit_c=1.

          2. Añade φ a la fase del target en el sector de TODOS los controles:
               ent_phase[(S_todos, target)] += encode(φ)
             Esto captura la fase relativa adicional e^{iφ} en |1⟩_target
             cuando el control está activo.

        El efecto neto:
          - A_{controles=1, target=0} → A × e^{-iφ/2}   ← sólo modif. 1
          - A_{controles=1, target=1} → A × e^{+iφ/2}   ← modif.1 × e^{iφ}
          - A_{controles=0, ...}      → A (sin cambio)

        Solo controles activos en |1⟩ están implementados.
        Todos los controles deben tener índice menor que target.

    No modifica amp ni ent_amp (las amplitudes Y no cambian).
    Wrap automático a [-π, π).
    """
    if not (1 <= target <= d.N):
        raise ValueError(f"target={target} fuera de rango [1,{d.N}]")

    controls = controls or {}
    SCALE_2 = 2 * SCALE

    d_new = d.copy()

    def _wrap(n: int) -> int:
        return ((n + SCALE) % SCALE_2) - SCALE

    def _add_ent_phase(d_obj: NormalFormData, key, delta: int) -> None:
        """Suma delta a ent_phase[key] con wrap y limpieza sparse."""
        old = int(d_obj.ent_phase.get(key, np.int32(0)))
        new = _wrap(old + delta)
        if new != 0:
            d_obj.ent_phase[key] = np.int32(new)
        elif key in d_obj.ent_phase:
            del d_obj.ent_phase[key]

    delta_n = int(encode(phi))
    half_n  = int(encode(phi / 2))

    if not controls:
        # ── Caso simple: modifica fase base φ_{∅,target} ──────────────────
        old_n = int(d.phase[target - 1])
        d_new.phase[target - 1] = np.int32(_wrap(old_n + delta_n))

    else:
        # ── Validaciones ───────────────────────────────────────────────────
        S_zeros = [q for q, v in controls.items() if v == 0]
        S_ones  = sorted(q for q, v in controls.items() if v == 1)

        if S_zeros:
            raise NotImplementedError(
                "Controles Rz en estado |0⟩ aún no implementados. "
                "Use controls={q: 1} para controles activos en |1⟩."
            )
        if any(c >= target for c in S_ones):
            raise ValueError(
                f"En la NF los controles deben ser < target={target}. "
                f"Controles fuera de rango: {[c for c in S_ones if c >= target]}"
            )

        # ── Modificación 1: fase del control de mayor índice ──────────────
        # Rz(φ) en el componente |1⟩ del control activo introduce e^{-iφ/2}
        # en todas las amplitudes con bit_control_mayor=1 en su sector.
        c_max        = max(S_ones)
        S_otros      = frozenset(S_ones) - {c_max}

        if S_otros:
            # Hay más de un control: modificar ent_phase del control mayor
            key_c = (S_otros, c_max)
            _add_ent_phase(d_new, key_c, -half_n)
        else:
            # Solo un control: modificar fase base del qubit control
            old_c = int(d_new.phase[c_max - 1])
            d_new.phase[c_max - 1] = np.int32(_wrap(old_c - half_n))

        # ── Modificación 2: fase del target en el sector de controles ─────
        # La fase relativa e^{iφ} entre |1⟩_target y |0⟩_target en el
        # sector donde todos los controles = 1.
        S_all   = frozenset(S_ones)
        key_t   = (S_all, target)
        _add_ent_phase(d_new, key_t, delta_n)

    return d_new


def apply_CZ(d: NormalFormData, ctrl: int, tgt: int) -> NormalFormData:
    """
    Aplica la puerta CZ(ctrl, tgt) de forma exacta en la NF.

    CZ |00⟩ = |00⟩,  CZ |01⟩ = |01⟩,  CZ |10⟩ = |10⟩,  CZ |11⟩ = -|11⟩.

    Implementación: sólo la Modificación 2 de apply_Rz con φ=π, es decir,
    añadir encode(π) a ent_phase[(frozenset({ctrl}), tgt)].
    No hay kickback de fase sobre el qubit control (omite Modificación 1).

    Requisito: ctrl < tgt (convención de la NF).
    """
    if not (1 <= ctrl < tgt <= d.N):
        raise ValueError(
            f"CZ requiere 1 ≤ ctrl={ctrl} < tgt={tgt} ≤ {d.N}"
        )
    SCALE_2 = 2 * SCALE

    def _wrap(n: int) -> int:
        return ((n + SCALE) % SCALE_2) - SCALE

    d_new = d.copy()
    key = (frozenset({ctrl}), tgt)
    old = int(d_new.ent_phase.get(key, np.int32(0)))
    new = _wrap(old + SCALE)          # encode(π) = SCALE
    if new != 0:
        d_new.ent_phase[key] = np.int32(new)
    elif key in d_new.ent_phase:
        del d_new.ent_phase[key]
    return d_new


def apply_CNOT(d: NormalFormData, N: int, ctrl: int, tgt: int,
               tol: float = 1e-9) -> NormalFormData:
    """
    Aplica la puerta CNOT(ctrl, tgt) exacta en la NF.

    La identidad de descomposición en la NF es:
        CNOT(ctrl, tgt) = CRy(π)(ctrl, tgt)  ·  CZ(ctrl, tgt)

    CRy(π) aplica el flip de bit pero introduce −1 en |ctrl=1, tgt=1⟩→|ctrl=1, tgt=0⟩.
    CZ corrige ese signo multiplicando |ctrl=1, tgt=1⟩ por −1 antes del flip,
    de modo que el resultado global es correcto.

    Admite los dos sentidos:

      · ctrl < tgt  (control «hacia delante», el natural en la NF):
            CZ(ctrl, tgt) y después CRy(π) con control anterior al target.

      · ctrl > tgt  (control «hacia atrás»):
            la misma identidad, pero con código distinto en ambos pasos:
            - CZ es simétrica, así que se aplica como CZ(tgt, ctrl) para
              respetar el orden que exige apply_CZ;
            - la CRy(π) tiene el control en un qubit POSTERIOR al target.
              En la NF el ángulo de tgt no puede depender de qubits
              posteriores, así que apply_gate no puede tocar solo θ_tgt:
              recalcula el bloque entrelazado {tgt, …, ctrl} (statevec del
              bloque + re-extracción), con coste O(|Q|·2^|Q|).

    En ambos casos la puerta es exacta: CNOT|c,t⟩ = |c, t⊕c⟩ sin signos.
    """
    if ctrl == tgt:
        raise ValueError("apply_CNOT: control y target deben ser distintos")
    if not (1 <= ctrl <= N and 1 <= tgt <= N):
        raise ValueError(f"apply_CNOT: qubits fuera de rango [1,{N}]")

    if ctrl < tgt:
        # Paso 1: CZ — aplica −1 al sector |11⟩ ANTES del flip de bit
        #   |11⟩ → -|11⟩, todo lo demás sin cambio
        d1 = apply_CZ(d, ctrl, tgt)
        # Paso 2: CRy(π) — flip de bit sobre tgt condicionado a ctrl=1
        #   -|11⟩ → -(-|10⟩) = +|10⟩  ✓
        #   +|10⟩ →  +|11⟩             ✓
        d2, _ = apply_gate(d1, N, tgt, {ctrl: 1}, np.pi, tol)
    else:
        # Control posterior al target.
        # Paso 1: CZ simétrica, aplicada con el orden (menor, mayor)
        d1 = apply_CZ(d, tgt, ctrl)
        # Paso 2: CRy(π) sobre tgt controlada por un qubit posterior
        d2, _ = apply_gate(d1, N, tgt, {ctrl: 1}, np.pi, tol)
    return d2


def apply_gate(theta, N: int, target: int, controls: dict,
               alpha: float, tol: float = 1e-9) -> tuple:
    """
    Aplica Ry(alpha) sobre `target`, controlada por `controls`, al estado
    representado en forma normal.

    Parámetros
    ----------
    theta    : NormalFormData  o  dict {(frozenset(S), i): float}  (legacy)
    N        : número total de qubits
    target   : qubit objetivo (1-indexado)
    controls : {qubit(1-indexado): 0|1}  — vacío para rotación local
    alpha    : ángulo de la rotación Y
    tol      : umbral "activo" para el grafo de entrelazamiento

    Devuelve
    --------
    theta_new : mismo tipo que theta
    info      : {'block': tamaño del bloque, 'residual': error de extracción}
    """
    # ── Validación ────────────────────────────────────────────────────────────
    if not (1 <= target <= N):
        raise ValueError(f"target={target} fuera de rango [1,{N}]")
    for q, v in controls.items():
        if not (1 <= q <= N):
            raise ValueError(f"qubit de control {q} fuera de rango [1,{N}]")
        if q == target:
            raise ValueError("un qubit no puede controlarse a sí mismo")
        if v not in (0, 1):
            raise ValueError(f"valor de control inválido para q{q}: {v}")

    # ── Delegar según tipo ────────────────────────────────────────────────────
    if isinstance(theta, NormalFormData):
        return _apply_gate_data(theta, N, target, controls, alpha, tol)
    else:
        return _apply_gate_dict(theta, N, target, controls, alpha, tol)


def _apply_gate_1q_exact(d_local: NormalFormData, alpha: float) -> NormalFormData:
    """
    Fast path: un único qubit, rotación local.

    Sin fase activa: Ry(α) → θ' = θ + α/2.  O(1).
    Con fase (φ ≠ 0): reconstruir via statevec complejo.  O(1) (N=1 → 2 componentes).
    """
    if d_local.phase[0] == 0 and not d_local.sector_sign:
        t_new = decode(d_local.amp[0]) + alpha / 2
        return NormalFormData(
            N=1,
            amp=np.array([encode(t_new)], dtype=np.int32),
            phase=np.zeros(1, dtype=np.int32),
        )
    else:
        v = _build_state_data(d_local)          # complex128
        ca, sa = np.cos(alpha / 2), np.sin(alpha / 2)
        v_new = np.array([ca * v[0] - sa * v[1],
                          sa * v[0] + ca * v[1]], dtype=np.complex128)
        return _extract_nfN_from_statevec(v_new)


def _apply_gate_2q_exact(d_local: NormalFormData, target_l: int,
                          controls_l: dict, alpha: float) -> NormalFormData:
    """
    Fast path: bloque de 2 qubits, TODOS los casos (sin fases).

    Casos cubiertos (target_l ∈ {1,2}, controls_l ∈ {}, {1:0}, {1:1}, {2:0}, {2:1}):

      target_l=2, {}     → Ry(q2)           θ'₂ = θ₂+α/2
      target_l=2, {1:1}  → CRy(q1→q2, |1⟩)  θ'₁₂ = θ₁₂+α/2
      target_l=2, {1:0}  → C0Ry(q1→q2, |0⟩) θ'₂=θ₂+α/2, θ'₁₂=θ₁₂−α/2
      target_l=1, {}     → Ry(q1)           fórmula compleja (w₀, w₁)
      target_l=1, {2:1}  → CRy(q2→q1, |1⟩)  sector |1⟩ de q2 rota
      target_l=1, {2:0}  → C0Ry(q2→q1, |0⟩) sector |0⟩ de q2 rota

    Exacto, O(1), residual = 0.
    """
    assert d_local.N == 2

    theta1  = decode(d_local.amp[0])
    theta2  = decode(d_local.amp[1])
    theta12 = decode(d_local.ent_amp.get((frozenset({1}), 2), np.int32(0)))

    ca, sa = np.cos(alpha / 2), np.sin(alpha / 2)
    c1, s1 = np.cos(theta1),    np.sin(theta1)
    c2, s2 = np.cos(theta2),    np.sin(theta2)
    c2p = np.cos(theta2 + theta12)
    s2p = np.sin(theta2 + theta12)

    # ── Caso 2: Ry(α) sobre q2 ───────────────────────────────────────────────
    if target_l == 2 and not controls_l:
        t1_new, t2_new, t12_new = theta1, theta2 + alpha / 2, theta12

    # ── Caso 3a: CRy(q1→q2), control |1⟩ ────────────────────────────────────
    elif target_l == 2 and controls_l == {1: 1}:
        t1_new, t2_new, t12_new = theta1, theta2, theta12 + alpha / 2

    # ── Caso 3b: C0Ry(q1→q2), control |0⟩ ───────────────────────────────────
    #   Sector |0⟩ de q1 rota en q2: θ'₂ = θ₂+α/2, θ'₁₂ = θ₁₂−α/2
    elif target_l == 2 and controls_l == {1: 0}:
        t1_new, t2_new, t12_new = theta1, theta2 + alpha / 2, theta12 - alpha / 2

    # ── Caso 1: Ry(α) sobre q1 ───────────────────────────────────────────────
    elif target_l == 1 and not controls_l:
        w0 = complex(ca * c1 - sa * s1 * np.cos(theta12),
                     -sa * s1 * np.sin(theta12))
        w1 = complex(sa * c1 + ca * s1 * np.cos(theta12),
                      ca * s1 * np.sin(theta12))
        t1_new  = np.arcsin(np.clip(abs(w1), 0.0, 1.0))
        t2_new  = theta2 + np.angle(w0)
        t12_new = np.angle(w1) - np.angle(w0)

    # ── Caso 4a: CRy(q2→q1), control |1⟩ ────────────────────────────────────
    #   A₀₀=c₁c₂, A₁₀=s₁c₂₊ sin cambio; A₀₁, A₁₁ rotan
    elif target_l == 1 and controls_l == {2: 1}:
        A00 = c1 * c2
        A10 = s1 * c2p
        A01_new = ca * c1 * s2 - sa * s1 * s2p
        A11_new = sa * c1 * s2 + ca * s1 * s2p
        s1p = np.sqrt(np.clip(A10 ** 2 + A11_new ** 2, 0.0, 1.0))
        t1_new  = np.arcsin(s1p)
        t2_new  = np.arctan2(A01_new, A00)
        t12_new = np.arctan2(A11_new, A10) - t2_new if s1p > 1e-14 else 0.0

    # ── Caso 4b: C0Ry(q2→q1), control |0⟩ ───────────────────────────────────
    #   A₀₁=c₁s₂, A₁₁=s₁s₂₊ sin cambio; A₀₀, A₁₀ rotan
    elif target_l == 1 and controls_l == {2: 0}:
        A01 = c1 * s2
        A11 = s1 * s2p
        A00_new = ca * c1 * c2 - sa * s1 * c2p
        A10_new = sa * c1 * c2 + ca * s1 * c2p
        s1p = np.sqrt(np.clip(A10_new ** 2 + A11 ** 2, 0.0, 1.0))
        t1_new  = np.arcsin(s1p)
        t2_new  = np.arctan2(A01, A00_new)
        t12_new = np.arctan2(A11, A10_new) - t2_new if s1p > 1e-14 else 0.0

    else:
        raise ValueError(
            f"Caso 2q no reconocido: target_l={target_l}, controls_l={controls_l}")

    # ── Reconstruir NormalFormData ────────────────────────────────────────────
    amp_new = np.array([encode(t1_new), encode(t2_new)], dtype=np.int32)
    ent_new: dict = {}
    v12 = encode(t12_new)
    if v12 != 0:
        ent_new[(frozenset({1}), 2)] = v12

    return NormalFormData(
        N=2,
        amp=amp_new,
        phase=np.zeros(2, dtype=np.int32),
        ent_amp=ent_new,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Fast path N=3: extracción analítica O(1) desde statevec
# ─────────────────────────────────────────────────────────────────────────────

def _extract_nf3_from_statevec(v: np.ndarray) -> NormalFormData:
    """
    Extrae NormalFormData (N=3) desde un vector de 8 amplitudes reales.

    Convención de índices (N=3, bit k ↔ qubit k+1):
      v[0]=A₀₀₀, v[1]=A₀₀₁, v[2]=A₀₁₀, v[3]=A₀₁₁,
      v[4]=A₁₀₀, v[5]=A₁₀₁, v[6]=A₁₁₀, v[7]=A₁₁₁

    Extracción analítica en O(1):
      sin θ₁  = √(v₄²+v₅²+v₆²+v₇²)
      θ₂     = arctan2(√(v₂²+v₃²), √(v₀²+v₁²))   sector b₁=0
      arg₂|₁  = arctan2(√(v₆²+v₇²), √(v₄²+v₅²))   sector b₁=1 → θ₁₂=arg₂|₁-θ₂
      θ₃     = arctan2(v₁, v₀)
      θ₂₃    = arctan2(v₃, v₂) − θ₃
      θ₁₃    = arctan2(v₅, v₄) − θ₃
      θ₁₂₃   = arctan2(v₇, v₆) − θ₃ − θ₂₃ − θ₁₃

    Exacto, residual ≈ 0 (precisión float64).
    """
    EPS = 1e-14

    # θ₁  (arctan2 es numéricamente estable en todos los ángulos, a diferencia de arcsin cerca de π/2)
    s1_sq = v[4]**2 + v[5]**2 + v[6]**2 + v[7]**2
    s0_sq = v[0]**2 + v[1]**2 + v[2]**2 + v[3]**2
    theta1 = np.arctan2(np.sqrt(s1_sq), np.sqrt(s0_sq))

    # θ₂ desde sector b₁=0
    n00 = np.sqrt(v[0]**2 + v[1]**2)
    n01 = np.sqrt(v[2]**2 + v[3]**2)
    theta2 = np.arctan2(n01, n00) if (n00 > EPS or n01 > EPS) else 0.0

    # θ₁₂ desde sector b₁=1
    n10 = np.sqrt(v[4]**2 + v[5]**2)
    n11 = np.sqrt(v[6]**2 + v[7]**2)
    arg2_1 = np.arctan2(n11, n10) if (n10 > EPS or n11 > EPS) else theta2
    theta12 = arg2_1 - theta2

    # θ₃ desde sector (b₁=0, b₂=0)
    theta3 = np.arctan2(v[1], v[0]) if (abs(v[0]) > EPS or abs(v[1]) > EPS) else 0.0

    # θ₂₃ desde sector (b₁=0, b₂=1)
    if abs(v[2]) > EPS or abs(v[3]) > EPS:
        theta23 = np.arctan2(v[3], v[2]) - theta3
    else:
        theta23 = 0.0

    # θ₁₃ desde sector (b₁=1, b₂=0)
    if abs(v[4]) > EPS or abs(v[5]) > EPS:
        theta13 = np.arctan2(v[5], v[4]) - theta3
    else:
        theta13 = 0.0

    # θ₁₂₃ desde sector (b₁=1, b₂=1)
    if abs(v[6]) > EPS or abs(v[7]) > EPS:
        theta123 = np.arctan2(v[7], v[6]) - theta3 - theta23 - theta13
    else:
        theta123 = 0.0

    amp = np.array([encode(theta1), encode(theta2), encode(theta3)], dtype=np.int32)
    ent: dict = {}
    for key, val in [
        ((frozenset({1}), 2), theta12),
        ((frozenset({1}), 3), theta13),
        ((frozenset({2}), 3), theta23),
        ((frozenset({1, 2}), 3), theta123),
    ]:
        ev = encode(val)
        if ev != 0:
            ent[key] = ev

    return NormalFormData(N=3, amp=amp, phase=np.zeros(3, dtype=np.int32), ent_amp=ent)


def _apply_gate_3q_exact(d_local: NormalFormData, target_l: int,
                          controls_l: dict, alpha: float) -> NormalFormData:
    """
    Fast path: bloque de 3 qubits, TODOS los casos (12 posibilidades base).

    Estrategia:
      1. Construye el statevec de 8 componentes.
      2. Aplica la puerta Ry(α) sobre el qubit `target_l` (1-indexado local),
         controlada por `controls_l`, como rotaciones 2×2 sobre los pares correctos.
      3. Extrae la nueva NormalFormData con _extract_nf3_from_statevec (O(1)).

    Exacto, O(1), residual ≈ 0 (precisión float64, sin Newton-LM).

    Convenio de posición de bit en el índice x ∈ {0..7}:
      qubit local k (1-indexado) → bit en posición (3-k) del índice x
      q1 → bit 2 (peso 4), q2 → bit 1 (peso 2), q3 → bit 0 (peso 1)
    """
    assert d_local.N == 3

    v = _build_state_data(d_local)
    v_new = v.copy()
    ca, sa = np.cos(alpha / 2), np.sin(alpha / 2)
    pos_t = 3 - target_l  # posición del bit de `target_l` en x

    for x in range(8):
        # Solo procesar cuando el bit del target es 0 (evitar duplicados)
        if (x >> pos_t) & 1:
            continue
        # Verificar controles
        if not all(((x >> (3 - c)) & 1) == cv for c, cv in controls_l.items()):
            continue
        x0 = x
        x1 = x | (1 << pos_t)
        v_new[x0] = ca * v[x0] - sa * v[x1]
        v_new[x1] = sa * v[x0] + ca * v[x1]

    return _extract_nf3_from_statevec(v_new)


# ─── Fast path exacto generalizado para N qubits ──────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# Completado de sectores imposibles
# ─────────────────────────────────────────────────────────────────────────────
#
# Un sector (valores de los qubits anteriores a i) es IMPOSIBLE si su
# probabilidad es 0.  Sus parámetros no afectan a ninguna amplitud, así que
# pueden tomar cualquier valor.  Rellenarlos con 0 (lo que hace la extracción
# por defecto) crea diferencias espurias en la base de Möbius: entradas que no
# describen nada y que, además, enlazan qubits que no están entrelazados.
#
# _complete_min prueba tres rellenos y se queda, para cada qubit y cada campo
# (θ, φ, σ) por separado, con el que deja menos entradas no nulas:
#   · cero            (el comportamiento anterior)
#   · hereda_primero  valor(S) = valor(S sin su qubit más antiguo)
#   · hereda_ultimo   valor(S) = valor(S sin su qubit más reciente)
# Como solo cambian sectores de probabilidad 0, el estado no cambia.

import os as _os
COMPLETION = _os.environ.get("SPHERIC_COMPLETION", "1") == "1"
_TOL_ENC = np.pi / (1 << 31) * 0.5       # media unidad de la codificación int32


def _inherit_first(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Sector inválido p ← p sin su bit más alto (qubit más antiguo)."""
    out = arr.copy()
    n = len(arr)
    k = 1
    while k < n:
        seg = slice(k, 2 * k)
        out[seg] = np.where(valid[seg], out[seg], out[0:k])
        k <<= 1
    return out


def _inherit_last(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Sector inválido p ← p sin su bit más bajo (qubit más reciente)."""
    out = arr.copy()
    n = len(arr)
    nb = n.bit_length() - 1
    p = np.arange(n, dtype=np.int64)
    for k in range(nb - 1, -1, -1):
        idx = p[(p & ((1 << (k + 1)) - 1)) == (1 << k)]      # bit más bajo = k
        src = idx - (1 << k)
        out[idx] = np.where(valid[idx], out[idx], out[src])
    return out


def _moebius_count(arr: np.ndarray, xor: bool) -> int:
    a = arr.copy()
    n_bits = len(a).bit_length() - 1
    for k in range(n_bits):
        st = 1 << k
        t = a.reshape(-1, st << 1)
        if xor:
            t[:, st:] ^= t[:, :st]
        else:
            t[:, st:] -= t[:, :st]
    if xor:
        return int(np.count_nonzero(a[1:])) + int(a[0] != 0)
    w = np.remainder(a + np.pi, 2 * np.pi) - np.pi
    return int(np.count_nonzero(np.abs(w[1:]) > _TOL_ENC))


def _complete_min(arr: np.ndarray, valid, xor: bool = False) -> np.ndarray:
    """Relleno de los sectores inválidos que minimiza las entradas (ver arriba)."""
    if not COMPLETION or valid is None or len(arr) < 2 or bool(np.all(valid)):
        return arr
    best, best_n = arr, _moebius_count(arr, xor)
    for f in (_inherit_first, _inherit_last):
        c = f(arr, valid)
        n = _moebius_count(c, xor)
        if n < best_n:
            best, best_n = c, n
    return best


def _branch_valid(v_sq: np.ndarray, i: int, b: int):
    """valid[p] = la rama x_i = b del sector p tiene probabilidad > 0.
    φᵢ(p) solo importa si la rama |1⟩ existe; σᵢ(p) solo si existe la |0⟩."""
    w = v_sq.reshape(1 << i, -1).sum(axis=1)
    return w[b::2] > 1e-28


def _prefix_valid(v_sq: np.ndarray, i: int):
    """valid[p] = probabilidad del prefijo p (qubits 1..i-1) > 0."""
    if i == 1:
        return None
    w = v_sq.reshape(1 << (i - 1), -1).sum(axis=1)
    return w > 1e-28


# ─── Möbius en enteros ────────────────────────────────────────────────────────
# Con INT_MOEBIUS (por defecto) los valores de cada sector se codifican primero
# (redondeo a la unidad π/2^31) y la transformada de Möbius se hace en enteros,
# módulo 2^32.  Así, al volver a evaluar el polinomio, cada sector recupera su
# valor codificado exacto: el error por sector es ≤ ½ unidad, en lugar de la
# suma de los redondeos de hasta 2^m coeficientes de la versión en coma flotante.
INT_MOEBIUS = _os.environ.get("SPHERIC_INT_MOEBIUS", "1") == "1"


def _encode_values(a) -> np.ndarray:
    """Valores en radianes → enteros codificados (int64), envueltos a [−π, π)."""
    a = np.asarray(a, dtype=np.float64)
    w = np.remainder(a + np.pi, 2 * np.pi) - np.pi
    n = np.rint(w * (SCALE / np.pi)).astype(np.int64)
    return ((n + SCALE) % (2 * SCALE)) - SCALE


def _moebius_int(a: np.ndarray, n_bits: int) -> np.ndarray:
    a = np.array(a, dtype=np.int64)
    for k in range(n_bits):
        st = 1 << k
        t = a.reshape(-1, st << 1)
        t[:, st:] -= t[:, :st]
    return ((a + SCALE) % (2 * SCALE)) - SCALE


def _coef(x) -> int:
    """Coeficiente almacenable: entero ya codificado, o radianes (versión float)."""
    if isinstance(x, (np.integer, int)):
        return int(x)
    return int(encode(math.remainder(float(x), 2.0 * math.pi)))


def _extract_nfN_from_statevec(v: np.ndarray) -> NormalFormData:
    """
    Extrae NormalFormData desde un statevec de 2^N amplitudes (reales o complejas).

    Caso real  (v.dtype float64): extrae solo θ (igual que antes).
    Caso complejo (v.dtype complex128): extrae θ Y φ.

    Algoritmo para θ (ambos casos):
      Inversión de Möbius SOS vectorizada, O(N·2^N).
      Para i < N: usa norms² (|v|²) → arctan2(n1,n0) ∈ [0,π/2].
      Para i = N: arctan2 firmado sobre pares (v[2p], v[2p+1]).

    Algoritmo para φ (caso complejo):
      "Pelado" de fases, nivel a nivel i=1→N.

      Invariante al entrar al nivel i:
        w[x] = |v[x]| · e^{i · Σ_{j≥i, x_j=1} φ_j(S_j(x))}
      Con el sufijo=0 como representante para el sector (p, bit_i=0) o (p, bit_i=1):
        x0 = p << (N-i+1)          (bit_i=0, bits_{i+1..N}=0)
        x1 = x0 | (1 << (N-i))    (bit_i=1, bits_{i+1..N}=0)
        phase(w[x0]) = 0           (todos los j≥i tienen x_j=0 → sin fase)
        phase(w[x1]) = φ_i(S(p))  (solo qubit i activo del rango ≥i)
        → φ_i(S(p)) = angle(w[x1])
      Tras extraer φ_i: se "de-fase" w multiplicando e^{-iφ_i(p)} en todo x con bit_i=1.

      Complejidad: O(N·2^N). Exacto.

    Convenio de sector:
      bit k de p (k=0..i-2) → qubit (i-1-k) ∈ S.
    """
    import math

    n = len(v)
    N = int(np.log2(n))
    EPS = 1e-14

    is_complex = np.iscomplexobj(v)

    if is_complex:
        v   = v.astype(np.complex128, copy=False)
        v_sq = np.abs(v) ** 2
        w    = v.copy()                    # se va de-fasando in-place

        # Normas por prefijo: nb[m][q] = Σ |v[x]|² sobre x con prefijo q (m bits)
        _THR = EPS * EPS
        nb = [None] * (N + 1)
        nb[N] = v_sq
        for m in range(N - 1, -1, -1):
            nb[m] = nb[m + 1][0::2] + nb[m + 1][1::2]

        def _rep(q, m):
            """
            Representante voraz de los prefijos q (m bits): completa cada qubit
            posterior con 0 si esa rama tiene peso, y con 1 si no.  Garantiza
            que el representante es no nulo siempre que el prefijo lo sea
            (la elección «sufijo = 0…0» falla cuando un qubit posterior tiene
            θ = π/2 en ese sector y la fase se pierde).
            """
            q = np.asarray(q, dtype=np.int64)
            for k in range(m, N):
                q0 = q << 1
                q = np.where(nb[k + 1][q0] > _THR, q0, q0 | 1)
            return q

        # Eliminar la fase global: el representante de la raíz queda real > 0
        _r0 = int(_rep(np.zeros(1, dtype=np.int64), 0)[0])
        if abs(w[_r0]) > EPS:
            w *= np.exp(-1j * np.angle(w[_r0]))
    else:
        v    = v.astype(np.float64, copy=False)
        v_sq = v ** 2

    indices = np.arange(n, dtype=np.int64)

    theta_arrays: list = []
    phi_arrays:   list = []    # vacío si no hay fases
    _last_neg_mask    = None   # máscara de sectores con signo negativo en |0⟩ (último qubit)
    _last_v1_neg_mask = None   # máscara de sectores con signo negativo en |1⟩ (último qubit)

    for i in range(1, N + 1):
        n_sectors = 1 << (i - 1)
        n_bits    = i - 1

        # ── Extracción especial del último qubit en modo complejo ────────────
        # Hay que extraer φ_N ANTES de θ_N.  Por invariante del de-fase
        # intermedio, w[x0_last].real es SIEMPRE POSITIVO en modo complejo:
        # el de-fase de los qubits anteriores absorbe cualquier signo negativo
        # via la fase φ_parent.  Por ello NO se necesita neg_mask aquí.
        if is_complex and i == N:
            p_arr   = np.arange(n_sectors, dtype=np.int64)
            x0_last = p_arr << 1          # bit_N=0
            x1_last = (p_arr << 1) | 1   # bit_N=1
            abs0_l  = np.abs(w[x0_last])
            abs1_l  = np.abs(w[x1_last])

            # φ canónico: ángulo relativo de w[x1] respecto a w[x0]
            # Referencia: representante del sector (x0 si la rama |0⟩ tiene
            # peso; si no, x1 → φ = 0)
            rp_last = np.where(abs0_l > EPS, x0_last, x1_last)
            phi_arr_last = np.where(
                abs1_l > EPS,
                np.angle(w[x1_last]) - np.angle(w[rp_last]),
                0.0,
            )

            # De-fase con φ canónico → w[x1] queda real positivo
            w[x1_last] *= np.exp(-1j * phi_arr_last)

            # θ: arctan2 sobre partes reales
            # w[x1] ≥ 0 por invariante (de-fasado arriba).
            # w[x0] es real pero puede ser negativo en el sector p=0 (índice 0)
            # si la amplitud |0...0⟩ original era negativa; se gestiona con
            # sector_sign igual que en modo real.
            v0_l  = w[x0_last].real
            v1_l  = w[x1_last].real
            valid = (np.abs(v0_l) > EPS) | (v1_l > EPS)
            arg_arr = np.where(valid, np.arctan2(v1_l, np.abs(v0_l)), 0.0)

            # Detectar amplitudes |0⟩ negativas → sector_sign (también en modo complejo)
            neg_mask_l = v0_l < -EPS
            _last_neg_mask = neg_mask_l

        # ── θ extraction (qubits intermedios o caso real) ────────────────────
        elif i < N:
            if n_bits > 0:
                prefix = (indices >> (N - i + 1)) & (n_sectors - 1)
            else:
                prefix = np.zeros(n, dtype=np.int64)
            bit_i_val = (indices >> (N - i)) & 1
            combined  = (prefix << 1) | bit_i_val
            nbin = np.bincount(combined.astype(np.intp),
                               weights=v_sq, minlength=n_sectors << 1)
            n0 = np.sqrt(nbin[0::2])
            n1 = np.sqrt(nbin[1::2])
            valid   = (n0 > EPS) | (n1 > EPS)
            arg_arr = np.where(valid, np.arctan2(n1, n0), 0.0)
        else:
            # Último qubit, caso real.
            # Canonicalización sector_sign (θ ∈ [0, π/2]):
            #   usar magnitudes para arctan2; guardar sign(v0) en sector_sign.
            p_arr   = np.arange(n_sectors, dtype=np.int64)
            v0      = v[p_arr << 1]
            v1      = v[(p_arr << 1) | 1]
            valid   = (np.abs(v0) > EPS) | (np.abs(v1) > EPS)
            arg_arr = np.where(valid, np.arctan2(np.abs(v1), np.abs(v0)), 0.0)

            # Detectar sectores con referencia negativa → sector_sign
            neg_mask_l = v0 < -EPS            # bool array, shape (n_sectors,)
            _last_neg_mask = neg_mask_l       # usado tras el bucle Möbius⁻¹

            # Detectar sectores con |1⟩ negativo → fase φ=π en ent_phase
            _last_v1_neg_mask = v1 < -EPS     # bool array, shape (n_sectors,)

        # Möbius⁻¹ para θ
        _valid_i = _prefix_valid(v_sq, i) if COMPLETION else None
        theta_arr = _complete_min(arg_arr, _valid_i).copy()
        if INT_MOEBIUS:
            theta_arr = _moebius_int(_encode_values(theta_arr), n_bits)
        else:
            for k in range(n_bits):
                stride = 1 << k
                t = theta_arr.reshape(-1, stride << 1)
                t[:, stride:] -= t[:, :stride]
        theta_arrays.append(theta_arr)

        # ── φ extraction (solo caso complejo, qubits 1..N-1) ─────────────────
        # Para i==N ya se hizo arriba (phi_arr_last) y w ya fue de-fasado.
        if is_complex:
            if i == N:
                phi_arr = phi_arr_last   # ya calculado
                # w ya de-fasado; no hay más acción de de-fase
            else:
                pos      = N - i
                n_suffix = 1 << (N - i)
                p_range  = np.arange(n_sectors, dtype=np.int64)
                x0_base  = p_range << (N - i + 1)
                x1_base  = x0_base | (1 << pos)

                # Representantes voraces (no nulos) de la rama |1⟩ y del sector
                q1    = (p_range << 1) | 1
                r1    = _rep(q1, i)
                rpar  = _rep(p_range, i - 1)
                has1  = nb[i][q1] > _THR
                phi_arr = np.where(
                    has1,
                    np.angle(w[r1]) - np.angle(w[rpar]),
                    0.0,
                )

                # De-fase: eliminar φ_i de todo x con bit_i=1
                all_suf = np.arange(n_suffix, dtype=np.int64)
                all_x1  = (p_range[:, None] << (N - i + 1) | (1 << pos) | all_suf[None, :]).ravel()
                pfac    = np.exp(-1j * phi_arr).repeat(n_suffix)
                w[all_x1] *= pfac

            # Möbius⁻¹ para φ
            phi_theta = _complete_min(np.asarray(phi_arr, dtype=np.float64),
                                      _branch_valid(v_sq, i, 1) if COMPLETION else None).copy()
            if INT_MOEBIUS:
                phi_theta = _moebius_int(_encode_values(phi_theta), n_bits)
            else:
                for k in range(n_bits):
                    stride = 1 << k
                    t = phi_theta.reshape(-1, stride << 1)
                    t[:, stride:] -= t[:, :stride]
            phi_arrays.append(phi_theta)

    # ── Construir NormalFormData ──────────────────────────────────────────────
    def _wrap(a: float) -> float:
        return math.remainder(a, 2.0 * math.pi)

    amp = np.array(
        [_coef(theta_arrays[i - 1][0]) for i in range(1, N + 1)],
        dtype=np.int32,
    )

    if is_complex:
        phase_enc = np.array(
            [_coef(phi_arrays[i - 1][0]) for i in range(1, N + 1)],
            dtype=np.int32,
        )
    else:
        phase_enc = np.zeros(N, dtype=np.int32)

    ent: dict = {}
    for i in range(1, N + 1):
        arr = theta_arrays[i - 1]
        for p in range(1, len(arr)):
            ev = _coef(arr[p])
            if ev != 0:
                S = frozenset(i - 1 - k for k in range(i - 1) if (p >> k) & 1)
                ent[(S, i)] = ev

    ent_phase_out: dict = {}
    if is_complex:
        for i in range(1, N + 1):
            parr = phi_arrays[i - 1]
            for p in range(1, len(parr)):
                ev = _coef(parr[p])
                if ev != 0:
                    S = frozenset(i - 1 - k for k in range(i - 1) if (p >> k) & 1)
                    ent_phase_out[(S, i)] = ev

    # ── ⚠ MECANISMO DE SIGNO 2/2: fase φ=±π para |1⟩ negativo (modo real) ──────
    # Complementario a sector_sign (mecanismo 1/2, más abajo).
    # Cuando v1[p] < 0 en el sector p del último qubit (statevec real),
    # representamos el signo como e^{iπ}·sin(θ) = −sin(θ).
    # Aplicamos Möbius⁻¹ XOR (mismo patrón que sector_sign) para obtener
    # las entradas diferenciales de ent_phase.
    # Nota: encode(−π) = −SCALE es válido en int32 (INT32_MIN exacto);
    #       e^{i(−π)} = e^{iπ} = −1, efecto físico idéntico.
    #
    # Relación con sector_sign:
    #   v0<0, v1>0  →  solo sector_sign activo
    #   v0>0, v1<0  →  solo ent_phase[±π] activo      ← este bloque
    #   v0<0, v1<0  →  AMBOS activos simultáneamente   ← ambos bloques
    # ⚠ No reordenar ni dividir estos dos bloques: deben escribir la misma
    #   _last_v1_neg_mask (este) y _last_neg_mask (sector_sign) de forma
    #   consistente.  Ver módulo docstring: «Mecanismos de signo».
    PI_NEG_ENC = int(-SCALE)   # encode(-π), válido en int32
    if _last_v1_neg_mask is not None and np.any(_last_v1_neg_mask):
        n_bits_last = N - 1
        parity = _complete_min(_last_v1_neg_mask.astype(np.int8),
                               _branch_valid(v_sq, N, 1) if COMPLETION else None, xor=True).copy()
        for k in range(n_bits_last):
            stride = 1 << k
            t = parity.reshape(-1, stride << 1)
            t[:, stride:] ^= t[:, :stride]     # XOR Möbius⁻¹
        if parity[0]:
            phase_enc[N - 1] = PI_NEG_ENC      # fase base del último qubit
        for p in range(1, len(parity)):
            if parity[p]:
                S = frozenset(N - 1 - k for k in range(n_bits_last) if (p >> k) & 1)
                ent_phase_out[(S, N)] = PI_NEG_ENC

    # ── ⚠ MECANISMO DE SIGNO 1/2: sector_sign para |0⟩ negativo (modo real) ───
    # Complementario al bloque ent_phase[±π] (mecanismo 2/2, justo arriba).
    # _last_neg_mask[p] = True cuando la amplitud |0⟩ (v0[p]) del sector p
    # del último qubit es negativa en el statevec real.
    #
    # El Möbius⁻¹ convierte la máscara acumulada en deltas diferenciales
    # (mismo patrón que ent_amp): sector_sign[(S,N)] = -1 registra solo el
    # *cambio* de signo entre sectores adyacentes, no el signo absoluto.
    # Como σ ∈ {±1}, la «diferencia» es el XOR de la paridad booleana.
    #
    # Relación con ent_phase[±π]:
    #   v0<0, v1>0  →  solo este bloque activo
    #   v0>0, v1<0  →  solo ent_phase[±π] activo (bloque anterior)
    #   v0<0, v1<0  →  AMBOS activos simultáneamente
    # ⚠ Ver módulo docstring: «Mecanismos de signo — ⚠ ACTUALIZACIÓN BIDIRECCIONAL».
    sector_sign_out: dict = {}
    if _last_neg_mask is not None and np.any(_last_neg_mask):
        n_bits_last = N - 1
        # Convertir bool → int (0/1) y aplicar Möbius⁻¹ XOR
        parity = _complete_min(_last_neg_mask.astype(np.int8),   # 1 donde signo=-1
                               _branch_valid(v_sq, N, 0) if COMPLETION else None, xor=True).copy()
        for k in range(n_bits_last):
            stride = 1 << k
            t = parity.reshape(-1, stride << 1)
            t[:, stride:] ^= t[:, :stride]        # XOR Möbius⁻¹
        # Guardar solo los sectores con paridad 1 (signo negativo diferencial)
        for p in range(len(parity)):
            if parity[p]:
                S = frozenset(N - 1 - k for k in range(n_bits_last) if (p >> k) & 1)
                sector_sign_out[(S, N)] = -1

    return NormalFormData(N=N, amp=amp, phase=phase_enc,
                         ent_amp=ent, ent_phase=ent_phase_out,
                         sector_sign=sector_sign_out)


def _apply_gate_nq_exact(d_local: NormalFormData, target_l: int,
                          controls_l: dict, alpha: float) -> NormalFormData:
    """
    Fast path exacto para bloque de N qubits (N ≥ 1, cualquier caso).

    Estrategia:
      1. Construye el statevec de 2^N componentes.
      2. Aplica Ry(α) como rotaciones 2×2 sobre los pares (x, x|bit_target).
      3. Extrae la NormalFormData analíticamente con _extract_nfN_from_statevec.

    Complejidad: O(N · 2^N). Exacto, residual ≈ 0.

    Convenio: qubit k (1-indexado local) → bit en posición (N-k) del índice x.
    """
    N = d_local.N
    v = _build_state_data(d_local)
    v_new = v.copy()
    ca, sa = np.cos(alpha / 2), np.sin(alpha / 2)
    pos_t  = N - target_l                      # posición del bit de target_l en x

    # Aplicación vectorizada de la rotación Ry(α) controlada
    x_all  = np.arange(1 << N, dtype=np.int64)
    mask   = (x_all & (1 << pos_t)) == 0       # target = 0
    for c, cv in controls_l.items():
        mask &= ((x_all >> (N - c)) & 1) == cv # cada control satisfecho
    x0 = x_all[mask]
    x1 = (x0 | (1 << pos_t)).astype(np.int64)
    tmp        = v[x0].copy()
    v_new[x0]  = ca * tmp   - sa * v[x1]
    v_new[x1]  = sa * tmp   + ca * v[x1]

    # Limpiar ceros negativos y ruido numérico para que _extract_nfN_from_statevec
    # calcule fases correctamente (np.angle(-0.+0.j) = π ≠ np.angle(0.+0.j) = 0)
    thresh = 1e-14
    small = np.abs(v_new) < thresh
    v_new[small] = 0.0

    return _extract_nfN_from_statevec(v_new)


def _apply_gate_data(d: NormalFormData, N: int, target: int,
                     controls: dict, alpha: float, tol: float) -> tuple:
    """Implementación con NormalFormData (int32)."""

    # 1) Componente conexa
    participants = set(controls) | {target}

    has_links = bool(d.ent_amp or d.ent_phase
                     or any(S for (S, _) in d.sector_sign))
    if not has_links:
        # Estado producto puro: cada qubit es su propio componente.
        # No hace falta recorrer los N qubits con entanglement_components.
        Q = sorted(participants)
    else:
        comps = entanglement_components(d, N, tol)
        Q = set(participants)
        for comp in comps:
            if participants & set(comp):
                Q |= set(comp)
        Q = sorted(Q)

    nQ = len(Q)

    # 2) Reindexado global → local
    g2l = {g: l + 1 for l, g in enumerate(Q)}

    # Extraer bloque local como NormalFormData (incluyendo fases)
    amp_local   = np.array([d.amp[g - 1]   for g in Q], dtype=np.int32)
    phase_local = np.array([d.phase[g - 1] for g in Q], dtype=np.int32)
    ent_local:       dict = {}
    ent_phase_local: dict = {}
    for i_local in range(1, nQ + 1):
        for r in range(1, i_local):
            for S_local in combinations(range(1, i_local), r):
                S_global = frozenset(Q[s - 1] for s in S_local)
                i_global = Q[i_local - 1]
                key_g    = (S_global, i_global)
                key_l    = (frozenset(S_local), i_local)
                v = d.ent_amp.get(key_g)
                if v is not None:
                    ent_local[key_l] = v
                vp = d.ent_phase.get(key_g)
                if vp is not None:
                    ent_phase_local[key_l] = vp

    # Extraer sector_sign para los qubits en Q (traducción global → local)
    Q_set = set(Q)
    sector_sign_local: dict = {}
    for (S_global, i_global), sval in d.sector_sign.items():
        if i_global in Q_set:
            # Por la invariante de componentes entrelazadas, todos los
            # elementos de S_global deben estar en Q.
            S_local = frozenset(g2l[s] for s in S_global)
            sector_sign_local[(S_local, g2l[i_global])] = sval

    d_local = NormalFormData(
        N=nQ,
        amp=amp_local,
        phase=phase_local,
        ent_amp=ent_local,
        ent_phase=ent_phase_local,
        sector_sign=sector_sign_local,
    )

    # 3) Aplicar puerta
    target_l   = g2l[target]
    controls_l = {g2l[c]: v for c, v in controls.items()}

    # sector_sign también es información de signo: los fast paths reales la ignoran
    has_local_phase = bool(np.any(d_local.phase != 0) or d_local.ent_phase
                           or d_local.sector_sign)

    if nQ == 1:
        d_local_new = _apply_gate_1q_exact(d_local, alpha)
        residual = 0.0
    elif nQ == 2 and not has_local_phase:
        # Fast path 2q analítico (solo si no hay fases)
        d_local_new = _apply_gate_2q_exact(d_local, target_l, controls_l, alpha)
        residual = 0.0
    else:
        # nQ ≥ 3 o 2q con fases: statevec complejo + Möbius extraction
        d_local_new = _apply_gate_nq_exact(d_local, target_l, controls_l, alpha)
        residual = 0.0

    # 4) Fusionar de vuelta (amp, phase, ent_amp, ent_phase, sector_sign)
    d_new = d.copy()
    for i_local in range(1, nQ + 1):
        i_global = Q[i_local - 1]
        d_new.amp[i_global - 1]   = d_local_new.amp[i_local - 1]
        d_new.phase[i_global - 1] = d_local_new.phase[i_local - 1]
        for r in range(1, i_local):
            for S_local in combinations(range(1, i_local), r):
                S_global = frozenset(Q[s - 1] for s in S_local)
                key_g    = (S_global, i_global)
                key_l    = (frozenset(S_local), i_local)
                # ent_amp
                v = d_local_new.ent_amp.get(key_l)
                if v is not None:
                    d_new.ent_amp[key_g] = v
                else:
                    d_new.ent_amp.pop(key_g, None)
                # ent_phase
                vp = d_local_new.ent_phase.get(key_l)
                if vp is not None:
                    d_new.ent_phase[key_g] = vp
                else:
                    d_new.ent_phase.pop(key_g, None)

    # sector_sign: borrar entradas antiguas para qubits en Q; copiar nuevas (local → global)
    for key in list(d_new.sector_sign.keys()):
        if key[1] in Q_set:
            del d_new.sector_sign[key]
    for (S_local, i_local_key), sval in d_local_new.sector_sign.items():
        S_global = frozenset(Q[s - 1] for s in S_local)
        i_global = Q[i_local_key - 1]
        d_new.sector_sign[(S_global, i_global)] = sval

    return d_new, {'block': nQ, 'residual': residual}


def _apply_gate_dict(theta: dict, N: int, target: int,
                     controls: dict, alpha: float, tol: float) -> tuple:
    """Implementación legacy (dict float64) — mantiene compatibilidad."""
    comps = entanglement_components(theta, N, tol)
    participants = set(controls) | {target}
    Q = set(participants)
    for comp in comps:
        if participants & set(comp):
            Q |= set(comp)
    Q = sorted(Q)
    nQ = len(Q)

    g2l = {g: l + 1 for l, g in enumerate(Q)}

    theta_local: dict = {}
    for i_local in range(1, nQ + 1):
        theta_local[(frozenset(), i_local)] = theta.get((frozenset(), Q[i_local - 1]), 0.0)
        for r in range(1, i_local):
            for S_local in combinations(range(1, i_local), r):
                S_global = frozenset(Q[s - 1] for s in S_local)
                i_global = Q[i_local - 1]
                theta_local[(frozenset(S_local), i_local)] = theta.get((S_global, i_global), 0.0)

    amps_local = _build_state_dict(nQ, theta_local)
    target_l = g2l[target]
    controls_l = {g2l[c]: v for c, v in controls.items()}
    G = _controlled_Ry_matrix(nQ, target_l, controls_l, alpha)
    amps_local_new = G @ amps_local
    theta_local_new, residual = extract_theta(amps_local_new, theta_local, nQ)

    theta_new = dict(theta)
    for (S_local, i_local), v in theta_local_new.items():
        S_global = frozenset(Q[s - 1] for s in S_local)
        i_global = Q[i_local - 1]
        theta_new[(S_global, i_global)] = v

    return theta_new, {'block': nQ, 'residual': residual}
