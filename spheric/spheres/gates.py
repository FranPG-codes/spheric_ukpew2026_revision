"""
spheres/gates.py
================

Definición de puertas cuánticas para el simulador de esferas.

Hay dos familias de puertas:
  • Gate   (Y) — rotaciones alrededor del eje Y (amplitudes reales).
  • GateZ  (Z) — rotaciones de fase alrededor del eje Z.

Todas son estructuras de datos puras; la ejecución la realiza Circuit.run()
despachando a NormalForm.apply_ry() o NormalForm.apply_rz() según el tipo.

Puertas Y disponibles
---------------------
Ry(target, alpha)                       — rotación Y local
CRy(control, target, alpha)             — Ry controlada (control en |1⟩)
C0Ry(control, target, alpha)            — Ry controlada (control en |0⟩)
CRy_multi(controls_dict, target, alpha) — Ry con controles arbitrarios {q: 0|1}
X(target)                               — NOT exacta = Ry(π) · Z
H(target)                               — Hadamard exacta = Ry(π/2) · Z
CNOT(control, target)                   — CNOT exacta (cualquier orden)

Puertas Z disponibles
---------------------
Rz(target, phi)                         — rotación de fase local
CRz(control, target, phi)               — Rz controlada (control en |1⟩)
CRz_multi(controls_dict, target, phi)   — Rz con controles {q: 1}
S(target)                               — puerta S = Rz(π/2)
T(target)                               — puerta T = Rz(π/4)
Z(target)                               — puerta Z = Rz(π)
CZ(control, target)                     — CZ exacta diag(1,1,1,−1), simétrica
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Gate:
    """
    Descripción de una puerta Ry (posiblemente controlada).

    Campos
    ------
    target   : qubit objetivo (1-indexado)
    alpha    : ángulo de rotación Y (en radianes)
    controls : dict {qubit(1-indexado): 0|1} — vacío para rotación local
    label    : etiqueta para visualización e impresión
    """
    target: int
    alpha: float
    controls: dict = field(default_factory=dict)
    label: str = ""

    def __post_init__(self):
        if self.target in self.controls:
            raise ValueError(f"El qubit {self.target} no puede controlarse a sí mismo.")
        for q, v in self.controls.items():
            if v not in (0, 1):
                raise ValueError(f"Valor de control inválido para q{q}: {v}")

    def __str__(self) -> str:
        if self.label:
            return self.label
        if not self.controls:
            return f"Ry(q{self.target}, {self.alpha:.4g})"
        ctrl_str = ",".join(f"q{q}={'|1⟩' if v==1 else '|0⟩'}" for q, v in self.controls.items())
        return f"Ry(q{self.target}, {self.alpha:.4g} | {ctrl_str})"

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True)
class GateH:
    """
    Puerta Hadamard exacta.

    H = Ry(π/2) · Z, implementada como Z(target) seguido de Ry(π/2).
    En la convención de esferas Z = diag(1, -1) exactamente, de modo que
    H = Ry(π/2) · Z sin factor de fase global.

    A diferencia de H = Ry(π/2) (alias incorrecto para estados distintos de |0⟩),
    esta puerta actúa correctamente sobre cualquier estado de entrada:
        H|0⟩ = |+⟩,  H|1⟩ = |−⟩

    Campos
    ------
    target : qubit objetivo (1-indexado)
    """
    target: int
    label: str = ""

    def __str__(self) -> str:
        if self.label:
            return self.label
        return f"H(q{self.target})"

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True)
class GateCNOT:
    """
    Puerta CNOT exacta (no alias de CRy(π)).

    GateCNOT se implementa como CZ(ctrl,tgt) seguido de CRy(π)(ctrl,tgt),
    lo que da el CNOT estándar sin el signo espurio de CRy(π)|1⟩ = -|0⟩.

    Campos
    ------
    control : qubit de control (1-indexado)
    target  : qubit objetivo (1-indexado)
    """
    control: int
    target: int
    label: str = ""

    def __post_init__(self):
        if self.control == self.target:
            raise ValueError(f"El qubit {self.control} no puede controlarse a sí mismo.")

    def __str__(self) -> str:
        if self.label:
            return self.label
        return f"CNOT(q{self.control}→q{self.target})"

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True)
class GateX:
    """
    Puerta NOT exacta: X = Ry(π) · Z.

    Ry(π) por sí sola es [[0,−1],[1,0]] = X·Z: invierte el bit pero cambia el
    signo de |1⟩ → −|0⟩, lo que importa en superposiciones (p.ej. en las
    correcciones clásicas de la teleportación).
    """
    target: int
    label: str = ""

    def __str__(self) -> str:
        return self.label or f"X(q{self.target})"

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True)
class GateCZ:
    """
    Puerta CZ exacta: diag(1, 1, 1, −1).

    No es CRz(π): con la convención de Rz controlada del motor,
    CRz(π) = diag(1, 1, −i, i).  CZ es simétrica en sus dos qubits.
    """
    control: int
    target: int
    label: str = ""

    def __post_init__(self):
        if self.control == self.target:
            raise ValueError(f"El qubit {self.control} no puede controlarse a sí mismo.")

    def __str__(self) -> str:
        return self.label or f"CZ(q{self.control},q{self.target})"

    def __repr__(self) -> str:
        return str(self)


@dataclass(frozen=True)
class GateZ:
    """
    Descripción de una puerta Rz (posiblemente controlada).

    Campos
    ------
    target   : qubit objetivo (1-indexado)
    phi      : ángulo de rotación Z / fase (en radianes)
    controls : dict {qubit(1-indexado): 1} — vacío para rotación local.
               Solo controles activos en |1⟩ están implementados.
    label    : etiqueta para visualización e impresión
    """
    target: int
    phi: float
    controls: dict = field(default_factory=dict)
    label: str = ""

    def __post_init__(self):
        if self.target in self.controls:
            raise ValueError(f"El qubit {self.target} no puede controlarse a sí mismo.")
        for q, v in self.controls.items():
            if v not in (0, 1):
                raise ValueError(f"Valor de control inválido para q{q}: {v}")

    def __str__(self) -> str:
        if self.label:
            return self.label
        if not self.controls:
            return f"Rz(q{self.target}, {self.phi:.4g})"
        ctrl_str = ",".join(f"q{q}=|1⟩" for q in self.controls)
        return f"Rz(q{self.target}, {self.phi:.4g} | {ctrl_str})"

    def __repr__(self) -> str:
        return str(self)


# ─── Constructores de puertas ────────────────────────────────────────────────

def Ry(target: int, alpha: float) -> Gate:
    """Rotación Y local: Ry(alpha) sobre el qubit `target`."""
    return Gate(target=target, alpha=alpha,
                label=f"Ry(q{target}, {alpha:.4g})")


def CRy(control: int, target: int, alpha: float) -> Gate:
    """Rotación Y controlada: Ry(alpha) sobre `target` si `control` == |1⟩."""
    return Gate(target=target, alpha=alpha, controls={control: 1},
                label=f"CRy(q{control}→q{target}, {alpha:.4g})")


def C0Ry(control: int, target: int, alpha: float) -> Gate:
    """Rotación Y controlada-|0⟩: Ry(alpha) sobre `target` si `control` == |0⟩."""
    return Gate(target=target, alpha=alpha, controls={control: 0},
                label=f"C0Ry(q{control}→q{target}, {alpha:.4g})")


def CRy_multi(controls: dict, target: int, alpha: float) -> Gate:
    """
    Rotación Y con controles arbitrarios.

    controls : {qubit: 0|1}  — cada qubit debe estar en el valor indicado
    """
    return Gate(target=target, alpha=alpha, controls=dict(controls),
                label=f"CRy({controls}→q{target}, {alpha:.4g})")


def X(target: int) -> GateX:
    """
    Puerta NOT exacta: X|0⟩ = |1⟩,  X|1⟩ = |0⟩.
    Se implementa como Z(target) seguido de Ry(target, π).
    """
    return GateX(target=target, label=f"X(q{target})")


def H(target: int) -> GateH:
    """
    Puerta Hadamard exacta: H = Ry(π/2) · Z.

    Actúa correctamente sobre cualquier estado:  H|0⟩=|+⟩,  H|1⟩=|−⟩.
    Se implementa en el circuito como Z(target) seguido de Ry(target, π/2).
    """
    return GateH(target=target, label=f"H(q{target})")


def Ry_half(target: int) -> Gate:
    """
    Rotación Ry(π/2) pura (sin corrección de fase).

    Solo equivale a Hadamard cuando el estado de partida es |0⟩ o |1⟩.
    Usa H(target) para la puerta Hadamard correcta.
    """
    return Gate(target=target, alpha=np.pi / 2, label=f"Ry_half(q{target})")


def CNOT(control: int, target: int) -> GateCNOT:
    """
    Puerta CNOT exacta: NOT sobre `target` si `control` == |1⟩.

    Internamente se descompone en CZ(ctrl,tgt) + CRy(π)(ctrl,tgt)
    para evitar el signo espurio de CRy(π)|1⟩ = -|0⟩.
    Admite control < target y control > target.
    """
    return GateCNOT(control=control, target=target,
                    label=f"CNOT(q{control}→q{target})")


# ─── Constructores de puertas Z ─────────────────────────────────────────────

def Rz(target: int, phi: float) -> GateZ:
    """Rotación Z local: Rz(phi) sobre el qubit `target`."""
    return GateZ(target=target, phi=phi,
                 label=f"Rz(q{target}, {phi:.4g})")


def CRz(control: int, target: int, phi: float) -> GateZ:
    """Rotación Z controlada: Rz(phi) sobre `target` si `control` == |1⟩."""
    return GateZ(target=target, phi=phi, controls={control: 1},
                 label=f"CRz(q{control}→q{target}, {phi:.4g})")


def CRz_multi(controls: dict, target: int, phi: float) -> GateZ:
    """
    Rotación Z con múltiples controles activos en |1⟩.

    controls : {qubit: 1}  — todos los controles deben ser < target.
    """
    return GateZ(target=target, phi=phi, controls=dict(controls),
                 label=f"CRz({controls}→q{target}, {phi:.4g})")


def S(target: int) -> GateZ:
    """Puerta S = Rz(π/2)."""
    return GateZ(target=target, phi=np.pi / 2, label=f"S(q{target})")


def T(target: int) -> GateZ:
    """Puerta T = Rz(π/4)."""
    return GateZ(target=target, phi=np.pi / 4, label=f"T(q{target})")


def Z(target: int) -> GateZ:
    """Puerta Z = Rz(π)."""
    return GateZ(target=target, phi=np.pi, label=f"Z(q{target})")


def CZ(control: int, target: int) -> GateCZ:
    """
    Puerta CZ exacta: fase −1 sobre |11⟩.
    Es simétrica: el orden de los qubits no importa.
    (No confundir con CRz(control, target, π) = diag(1, 1, −i, i).)
    """
    return GateCZ(control=control, target=target,
                  label=f"CZ(q{control},q{target})")


# ─── Utilidades ──────────────────────────────────────────────────────────────

def gate_list_str(gates: list) -> str:
    """Representación de una lista de puertas (Gate o GateZ) como cadena multilínea."""
    return "\n".join(f"  [{i:3d}] {g}" for i, g in enumerate(gates))
