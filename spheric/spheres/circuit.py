"""
spheres/circuit.py
==================

Circuit: secuencia de puertas que actúa sobre un estado en forma normal.

Uso básico
----------
    from spheres import Circuit, NormalForm
    from spheres.gates import H, CNOT

    c = Circuit(2)
    c.add(H(1))
    c.add(CNOT(1, 2))

    psi = c.run()              # parte de |00⟩ por defecto
    print(psi.probabilities()) # {'00': ~0.5, '11': ~0.5}

Métodos principales
-------------------
add(gate)              — añade una puerta al circuito
add_many(*gates)       — añade varias puertas
run(initial=None)      — ejecuta el circuito; inicial = NormalForm.zero si None
run_step_by_step(init) — generador: (gate, state_after) en cada paso
statevector(init)      — devuelve directamente el vector de amplitudes
depth()                — profundidad del circuito (nº de puertas)
draw()                 — representación textual del circuito
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Iterator

from .state import NormalForm
from .gates import Gate, GateH, GateX, GateZ, GateCNOT, GateCZ


def _apply_gate(state: NormalForm, gate) -> NormalForm:
    """Despacha Gate (Y), GateZ (Z), GateCNOT o GateH al método correcto de NormalForm."""
    if isinstance(gate, GateH):
        # H = Ry(π/2) · Z  (exacto, sin fase global)
        # Primero Z (fase π en |1⟩), luego Ry(π/2)
        state = state.apply_rz(gate.target, np.pi)
        return state.apply_ry(gate.target, np.pi / 2)
    elif isinstance(gate, GateX):
        # X = Ry(π) · Z  (exacto)
        state = state.apply_rz(gate.target, np.pi)
        return state.apply_ry(gate.target, np.pi)
    elif isinstance(gate, GateCNOT):
        return state.apply_cnot(gate.control, gate.target)
    elif isinstance(gate, GateCZ):
        return state.apply_cz(gate.control, gate.target)
    elif isinstance(gate, GateZ):
        return state.apply_rz(gate.target, gate.phi, gate.controls)
    elif isinstance(gate, Gate):
        return state.apply_ry(gate.target, gate.alpha, gate.controls)
    else:
        raise TypeError(f"Tipo de puerta desconocido: {type(gate)}")


class Circuit:
    """
    Circuito cuántico sobre N qubits, representado como lista ordenada de
    puertas Gate (rotaciones Y) y GateZ (rotaciones Z).

    El circuito es inmutable respecto al estado: run() devuelve un nuevo
    NormalForm en cada llamada, sin modificar el estado de entrada.
    """

    def __init__(self, N: int):
        if N < 1:
            raise ValueError("N debe ser ≥ 1")
        self._N = N
        self._gates: list[Gate] = []

    # ─── Construcción ────────────────────────────────────────────────────────

    @property
    def N(self) -> int:
        return self._N

    @property
    def gates(self) -> list[Gate]:
        """Lista de puertas (copia de lectura)."""
        return list(self._gates)

    def add(self, gate) -> "Circuit":
        """Añade una puerta (Gate o GateZ) al final del circuito. Devuelve self."""
        self._validate_gate(gate)
        self._gates.append(gate)
        return self

    def add_many(self, *gates) -> "Circuit":
        """Añade varias puertas. Devuelve self (encadenable)."""
        for g in gates:
            self.add(g)
        return self

    def __iadd__(self, gate) -> "Circuit":
        return self.add(gate)

    # ─── Ejecución ───────────────────────────────────────────────────────────

    def run(self, initial: Optional[NormalForm] = None) -> NormalForm:
        """
        Ejecuta el circuito completo.

        Parámetros
        ----------
        initial : NormalForm o None
            Estado inicial.  Si None, se usa |0...0⟩.

        Devuelve
        --------
        NormalForm con el estado tras aplicar todas las puertas.
        """
        state = initial if initial is not None else NormalForm.zero(self._N)
        self._check_N(state)
        for gate in self._gates:
            state = _apply_gate(state, gate)
        return state

    def run_step_by_step(
        self, initial: Optional[NormalForm] = None
    ) -> Iterator[tuple]:
        """
        Generador que aplica las puertas una a una.

        Yields
        ------
        (gate, state_after_gate)

        Uso:
            for gate, psi in circuit.run_step_by_step():
                print(gate, psi.probabilities())
        """
        state = initial if initial is not None else NormalForm.zero(self._N)
        self._check_N(state)
        for gate in self._gates:
            state = _apply_gate(state, gate)
            yield gate, state

    def statevector(self, initial: Optional[NormalForm] = None) -> np.ndarray:
        """Atajo: run() y devuelve directamente el statevector."""
        return self.run(initial).to_statevector()

    # ─── Información ─────────────────────────────────────────────────────────

    def depth(self) -> int:
        """Número total de puertas en el circuito."""
        return len(self._gates)

    def draw(self) -> str:
        """Representación textual del circuito."""
        if not self._gates:
            return f"Circuit(N={self._N}, vacío)"
        lines = [f"Circuit  N={self._N}  ({len(self._gates)} puertas)"]
        for i, g in enumerate(self._gates):
            lines.append(f"  [{i:3d}]  {g}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Circuit(N={self._N}, depth={self.depth()})"

    def __str__(self) -> str:
        return self.draw()

    # ─── Validación ──────────────────────────────────────────────────────────

    def _validate_gate(self, gate):
        if not isinstance(gate, (Gate, GateZ, GateCNOT, GateCZ, GateH, GateX)):
            raise TypeError(f"Se esperaba Gate, GateZ, GateCNOT, GateCZ o GateH, se recibió {type(gate)}")
        if isinstance(gate, (GateH, GateX)):
            if not (1 <= gate.target <= self._N):
                raise ValueError(
                    f"target={gate.target} fuera de rango [1,{self._N}]"
                )
            return
        if isinstance(gate, (GateCNOT, GateCZ)):
            if not (1 <= gate.control <= self._N):
                raise ValueError(
                    f"control={gate.control} fuera de rango [1,{self._N}]"
                )
            if not (1 <= gate.target <= self._N):
                raise ValueError(
                    f"target={gate.target} fuera de rango [1,{self._N}]"
                )
            return
        if not (1 <= gate.target <= self._N):
            raise ValueError(
                f"target={gate.target} fuera de rango [1,{self._N}]"
            )
        for q in gate.controls:
            if not (1 <= q <= self._N):
                raise ValueError(
                    f"qubit de control {q} fuera de rango [1,{self._N}]"
                )

    def _check_N(self, state: NormalForm):
        if state.N != self._N:
            raise ValueError(
                f"Estado de {state.N} qubits incompatible con circuito de {self._N} qubits"
            )
