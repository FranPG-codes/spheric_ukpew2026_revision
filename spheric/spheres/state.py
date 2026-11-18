"""
spheres/state.py
================

NormalForm: estructura de datos central del simulador.

Representa el estado puro de un sistema de N qubits mediante la forma normal
del artículo "Extending the Bloch sphere model to an N-qubit system":

    A_x = ∏_{i=1}^{N}  { cos(arg_i(x))  si x_i = 0
                        { sin(arg_i(x))  si x_i = 1

    arg_i(x) = θ_{∅,i} + Σ_{∅≠S⊆{1,...,i-1}, x_S=1} θ_{S,i}

Internamente los ángulos se almacenan como int32 (punto fijo) en un
NormalFormData.  La API pública permanece igual que la versión float64:
to_statevector(), probabilities(), apply_ry(), etc.

ALCANCE ACTUAL: parte real completa (amplitudes reales, rotaciones Y) más
fases Z (rotaciones Z, parámetros φ) para todos los qubits y sectores.
Las fases complejas de amplitudes negativas se representan via sector_sign.
"""

from __future__ import annotations

import numpy as np
from itertools import combinations
from typing import Optional

from ._codec import encode, decode, encode_arr
from ._engine import (
    NormalFormData,
    zero_data,
    product_data,
    random_data,
    dict_to_data,
    data_to_dict,
    build_state,
    entanglement_components,
    apply_gate,
    apply_Rz,
    apply_CZ,
    apply_CNOT,
    extract_theta,
    zero_theta,
)


class NormalForm:
    """
    Estado puro de N qubits en forma normal (int32 internamente, API pública
    igual que la versión float64 anterior).

    Construcción
    ------------
    NormalForm.zero(N)              →  |0...0⟩
    NormalForm.product(N, angles)   →  estado producto con ángulos dados
    NormalForm.random(N)            →  estado producto aleatorio
    NormalForm.from_statevector(v)  →  extrae forma normal de un statevector

    Operaciones
    -----------
    apply_ry(target, alpha, controls={})  →  nueva NormalForm tras puerta Y
    apply_rz(target, phi,  controls={})  →  nueva NormalForm tras puerta Z
    to_statevector()                       →  np.ndarray de 2^N amplitudes
    probabilities()                        →  dict {bitstring: probabilidad}
    entanglement_graph()                   →  dict nodos/aristas/pesos
    active_params(tol)                     →  parámetros θ no nulos (float64)
    info()                                 →  resumen textual
    """

    # ─── Construcción ────────────────────────────────────────────────────────

    def __init__(self, N: int, data: NormalFormData):
        """Constructor interno.  Usa los classmethods para crear instancias."""
        self._N = N
        self._data = data

    @classmethod
    def zero(cls, N: int) -> "NormalForm":
        """Estado |0...0⟩."""
        return cls(N, zero_data(N))

    @classmethod
    def product(cls, N: int, half_angles: list) -> "NormalForm":
        """
        Estado producto con ángulos individuales half_angles[i-1] = θ_i/2.
        Cada qubit i está en cos(θ_i/2)|0⟩ + sin(θ_i/2)|1⟩.
        """
        if len(half_angles) != N:
            raise ValueError(f"Se esperaban {N} ángulos, se recibieron {len(half_angles)}")
        return cls(N, product_data(N, [float(a) for a in half_angles]))

    @classmethod
    def random(cls, N: int, seed: Optional[int] = None) -> "NormalForm":
        """Estado producto aleatorio (sin entrelazamiento)."""
        rng = np.random.default_rng(seed)
        return cls(N, random_data(N, rng))

    @classmethod
    def from_statevector(cls, v: np.ndarray, N: Optional[int] = None,
                         tol: float = 1e-12) -> "NormalForm":
        """
        Extrae la forma normal a partir de un statevector.
        El vector se normaliza automáticamente.  Solo parte real.
        """
        v = np.asarray(v, dtype=float)
        v = v / np.linalg.norm(v)
        if N is None:
            N = int(np.round(np.log2(len(v))))
        if len(v) != 2 ** N:
            raise ValueError(f"El statevector tiene longitud {len(v)}, esperado 2^{N}={2**N}")

        theta0 = zero_theta(N)
        theta1, residual = extract_theta(v, theta0, N)
        data = dict_to_data(N, theta1)
        state = cls(N, data)
        state._last_residual = residual
        return state

    # ─── Propiedades ─────────────────────────────────────────────────────────

    @property
    def N(self) -> int:
        return self._N

    @property
    def theta(self) -> dict:
        """
        Copia de lectura de los parámetros θ como dict float64.
        {(frozenset(S), i): float}  — igual que la versión legacy.
        """
        return data_to_dict(self._data)

    @property
    def _data_raw(self) -> NormalFormData:
        """Acceso directo a NormalFormData (uso interno/avanzado)."""
        return self._data

    # ─── Conversión ──────────────────────────────────────────────────────────

    def to_statevector(self, canonical: bool = False,
                       tol: float = 1e-12) -> np.ndarray:
        """
        Vector de amplitudes de longitud 2^N.

        canonical : si True, elimina la fase global de forma que la primera
                    amplitud no nula sea real y positiva (misma convención que
                    QSimov ``get_state(canonical=True)``).
        """
        v = build_state(self._N, self._data)
        if canonical:
            v = np.asarray(v, dtype=complex)
            nz = np.flatnonzero(np.abs(v) > tol)
            if nz.size:
                a = v[nz[0]]
                v = v * (np.conj(a) / abs(a))
                v[nz[0]] = abs(a)
        return v

    def probabilities(self) -> dict:
        """
        Distribución de probabilidades en la base computacional.
        Devuelve {bitstring: prob}, donde prob = |amplitud|².
        Funciona tanto con statevectors reales como complejos.
        """
        amps = self.to_statevector()
        N = self._N
        return {
            format(x, f"0{N}b"): float(np.abs(amps[x]) ** 2)
            for x in range(2 ** N)
        }

    def prob_array(self) -> np.ndarray:
        """Array de probabilidades (índice = número entero del estado)."""
        return np.abs(self.to_statevector()) ** 2

    # ─── Aplicación de puertas ───────────────────────────────────────────────

    def apply_ry(self, target: int, alpha: float,
                 controls: Optional[dict] = None) -> "NormalForm":
        """
        Aplica Ry(alpha) sobre `target`, controlada por `controls`.

        Parámetros
        ----------
        target   : qubit objetivo (1-indexado)
        alpha    : ángulo de rotación Y
        controls : {qubit: 0|1} — vacío o None para rotación local

        Devuelve una nueva NormalForm (el estado original no se modifica).
        """
        controls = controls or {}
        data_new, info = apply_gate(self._data, self._N, target, controls, alpha)
        result = NormalForm(self._N, data_new)
        result._last_info = info
        return result

    def apply_rz(self, target: int, phi: float,
                 controls: Optional[dict] = None) -> "NormalForm":
        """
        Aplica Rz(phi) sobre `target`, controlada por `controls`.

        Parámetros
        ----------
        target   : qubit objetivo (1-indexado)
        phi      : ángulo de rotación Z (fase)
        controls : {qubit: 1} — vacío o None para rotación local.
                   Solo controles activos en |1⟩ están implementados.

        Operación O(1): no requiere reconstruir el statevector.
        Añade φ a la fase φ_{∅,target} (simple) o a δ_{S,target} (controlada).
        Si la entrada de entrelazamiento no existe, se crea a 0.

        Devuelve una nueva NormalForm (el estado original no se modifica).
        """
        controls = controls or {}
        data_new = apply_Rz(self._data, target, phi, controls)
        return NormalForm(self._N, data_new)

    def apply_cz(self, q1: int, q2: int) -> "NormalForm":
        """
        Aplica CZ = diag(1,1,1,−1) entre q1 y q2 (simétrica, orden indiferente).
        Operación O(1): una entrada ent_phase.  Devuelve una nueva NormalForm.
        """
        a, b = min(q1, q2), max(q1, q2)
        return NormalForm(self._N, apply_CZ(self._data, a, b))

    def apply_cnot(self, ctrl: int, tgt: int) -> "NormalForm":
        """
        Aplica CNOT(ctrl, tgt) de forma exacta.

        Parámetros
        ----------
        ctrl : qubit de control (1-indexado)
        tgt  : qubit objetivo (1-indexado), distinto de ctrl.

        Funciona en ambos sentidos (ctrl < tgt y ctrl > tgt); ver
        _engine.apply_CNOT para la diferencia de implementación.
        Devuelve una nueva NormalForm.
        """
        data_new = apply_CNOT(self._data, self._N, ctrl, tgt)
        return NormalForm(self._N, data_new)

    # ─── Medida con colapso ──────────────────────────────────────────────────

    def measure(self, qubit: int, rng=None, seed: Optional[int] = None,
                outcome: Optional[int] = None) -> tuple:
        """
        Mide `qubit` (1-indexado) en la base computacional y colapsa el estado.

        Devuelve (bit, estado_colapsado, probabilidad).  El estado original no
        se modifica; el estado colapsado es una nueva NormalForm normalizada en
        la que `qubit` vale `bit` con certeza.

            bit, psi, p = psi.measure(1)

        rng     : np.random.Generator para encadenar medidas reproducibles.
        seed    : semilla, si no se pasa rng.
        outcome : 0 ó 1 para forzar el resultado (post-selección).

        Ver spheres.measure.measure_qubit para los detalles.
        """
        from .measure import measure_qubit
        return measure_qubit(self, qubit, rng=rng, seed=seed, outcome=outcome)

    # ─── Análisis del entrelazamiento ────────────────────────────────────────

    def entanglement_components(self, tol: float = 1e-9) -> list:
        """
        Componentes conexas del grafo de entrelazamiento.
        Cada componente es una lista de qubits (1-indexados).
        """
        return entanglement_components(self._data, self._N, tol)

    def entanglement_graph(self, tol: float = 1e-9) -> dict:
        """
        Grafo de entrelazamiento como diccionario.
        Devuelve {'nodes': [1..N], 'edges': [(a, b, peso), ...]}.
        """
        nodes = list(range(1, self._N + 1))
        edges = []
        for (S, i), v in self._data.ent_amp.items():
            if S == frozenset() or v == 0:
                continue
            for j in S:
                edges.append((j, i, float(decode(v))))
        return {'nodes': nodes, 'edges': edges}

    def active_params(self, tol: float = 1e-9) -> dict:
        """Parámetros θ con valor absoluto > tol (devuelve dict float64)."""
        result = {}
        for i in range(1, self._N + 1):
            v = decode(self._data.amp[i - 1])
            if abs(v) > tol:
                result[(frozenset(), i)] = v
        for (S, i), enc in self._data.ent_amp.items():
            v = decode(enc)
            if abs(v) > tol:
                result[(S, i)] = v
        return result

    def n_active_entanglement(self, tol: float = 1e-9) -> int:
        """Número de parámetros de entrelazamiento activos (S ≠ ∅, |θ| > tol)."""
        return sum(1 for (S, i), v in self._data.ent_amp.items()
                   if S != frozenset() and abs(decode(v)) > tol)

    # ─── Información y representación ────────────────────────────────────────

    def info(self, tol: float = 1e-9) -> str:
        """Resumen textual del estado."""
        n_ent = self.n_active_entanglement(tol)
        comps = self.entanglement_components(tol)
        comp_str = ", ".join(str(c) for c in comps)
        lines = [
            f"NormalForm  N={self._N}  (int32, parte real, sin fases)",
            f"  Parámetros totales    : {self._N + len(self._data.ent_amp)}",
            f"  Entrelazamiento activo: {n_ent}",
            f"  Componentes conexas   : {comp_str}",
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        n_ent = self.n_active_entanglement()
        return f"NormalForm(N={self._N}, entanglement_active={n_ent})"

    # ─── Copia ───────────────────────────────────────────────────────────────

    def copy(self) -> "NormalForm":
        return NormalForm(self._N, self._data.copy())
