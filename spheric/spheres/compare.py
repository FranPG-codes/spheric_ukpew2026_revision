"""
spheres/compare.py
==================

Comparación del simulador de esferas con un simulador de statevector clásico.

Proporciona herramientas para:
  - Validar que apply_gate produce el resultado correcto frente a la matriz exacta.
  - Comparar circuitos completos con simuladores externos (Qiskit, si disponible).
  - Calcular fidelidad entre dos estados.

Funciones
---------
statevector_from_circuit(N, gates_seq)  — simula el circuito con matrices directas
fidelity(state1, state2)                — |⟨ψ1|ψ2⟩|²
compare_circuit(circuit, initial)       — tabla de comparación paso a paso
check_unitary(N, gates_seq, tol)        — verifica que el circuito es unitario
"""

from __future__ import annotations

import numpy as np
from typing import Optional

from .state import NormalForm
from .circuit import Circuit
from .gates import Gate
from ._engine import _controlled_Ry_matrix, build_state, zero_theta


# ─── Simulador de referencia (statevector por matrices) ──────────────────────

def _gate_matrix(N: int, gate: Gate) -> np.ndarray:
    """Construye la matriz 2^N × 2^N de la puerta en el espacio completo."""
    return _controlled_Ry_matrix(N, gate.target, gate.controls, gate.alpha)


def statevector_from_circuit(
    circuit: Circuit,
    initial: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Simula el circuito aplicando matrices directamente sobre el statevector.
    Sirve como referencia clásica exacta.

    Parámetros
    ----------
    circuit : Circuit a simular
    initial : np.ndarray de longitud 2^N (estado inicial real).
              Si None, se usa |0...0⟩.

    Devuelve
    --------
    np.ndarray de longitud 2^N con las amplitudes finales.
    """
    N = circuit.N
    if initial is None:
        # |0...0⟩: amplitud 1 en el índice 0
        v = np.zeros(2 ** N)
        v[0] = 1.0
    else:
        v = np.asarray(initial, dtype=float).copy()
        v /= np.linalg.norm(v)

    for gate in circuit.gates:
        M = _gate_matrix(N, gate)
        v = M @ v
    return v


# ─── Métricas ────────────────────────────────────────────────────────────────

def fidelity(state1: NormalForm, state2: NormalForm) -> float:
    """
    Fidelidad entre dos estados en forma normal.
    F = |⟨ψ1|ψ2⟩|²  (para estados puros reales = (v1 · v2)²)
    """
    if state1.N != state2.N:
        raise ValueError("Los estados tienen distinto número de qubits")
    v1 = state1.to_statevector()
    v2 = state2.to_statevector()
    return float(np.dot(v1, v2) ** 2)


def fidelity_vs_vector(state: NormalForm, v: np.ndarray) -> float:
    """Fidelidad entre NormalForm y un statevector externo."""
    sv = state.to_statevector()
    v = np.asarray(v, dtype=float)
    v = v / np.linalg.norm(v)
    return float(np.dot(sv, v) ** 2)


def max_amplitude_error(state: NormalForm, v_ref: np.ndarray) -> float:
    """Máxima diferencia absoluta entre amplitudes del estado y el vector de referencia."""
    sv = state.to_statevector()
    v_ref = np.asarray(v_ref, dtype=float)
    v_ref = v_ref / np.linalg.norm(v_ref)
    # Corrige posible diferencia de signo global
    if np.dot(sv, v_ref) < 0:
        v_ref = -v_ref
    return float(np.max(np.abs(sv - v_ref)))


# ─── Comparación paso a paso ─────────────────────────────────────────────────

def compare_circuit(
    circuit: Circuit,
    initial_state: Optional[NormalForm] = None,
    initial_vector: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> dict:
    """
    Ejecuta el circuito con ambos simuladores (esferas y matrices) y compara.

    Devuelve un diccionario con:
      'steps'   : lista de {gate, error_max, fidelity, block_size, residual}
      'final_error'    : error máximo de amplitudes al final
      'final_fidelity' : fidelidad final
    """
    N = circuit.N

    # Estado inicial de la forma normal
    state_nf = initial_state if initial_state is not None else NormalForm.zero(N)
    # Statevector de referencia
    if initial_vector is not None:
        v_ref = np.asarray(initial_vector, dtype=float)
    else:
        v_ref = state_nf.to_statevector()

    steps = []
    for gate in circuit.gates:
        # Esferas
        state_nf_new = state_nf.apply_ry(gate.target, gate.alpha, gate.controls)
        info = getattr(state_nf_new, "_last_info", {})

        # Referencia por matrices
        M = _gate_matrix(N, gate)
        v_ref_new = M @ v_ref

        # Métricas
        err = max_amplitude_error(state_nf_new, v_ref_new)
        fid = fidelity_vs_vector(state_nf_new, v_ref_new)

        step_info = {
            "gate": gate,
            "error_max": err,
            "fidelity": fid,
            "block_size": info.get("block", N),
            "residual": info.get("residual", float("nan")),
        }
        steps.append(step_info)

        if verbose:
            print(f"  {str(gate):<40}  err={err:.2e}  F={fid:.8f}  "
                  f"bloque={step_info['block_size']}  res={step_info['residual']:.2e}")

        state_nf = state_nf_new
        v_ref = v_ref_new

    final_err = max_amplitude_error(state_nf, v_ref)
    final_fid = fidelity_vs_vector(state_nf, v_ref)
    if verbose:
        print(f"\n  Error final máximo : {final_err:.2e}")
        print(f"  Fidelidad final    : {final_fid:.10f}")

    return {
        "steps": steps,
        "final_error": final_err,
        "final_fidelity": final_fid,
        "final_state_spheres": state_nf,
        "final_vector_reference": v_ref,
    }


# ─── Validación unitaria ─────────────────────────────────────────────────────

def is_circuit_real_unitary(circuit: Circuit, tol: float = 1e-10) -> bool:
    """
    Verifica que el producto de matrices del circuito es una matriz ortogonal
    (U^T U = I), lo que garantiza que preserva la norma del statevector.
    """
    N = circuit.N
    dim = 2 ** N
    U = np.eye(dim)
    for gate in circuit.gates:
        U = _gate_matrix(N, gate) @ U
    err = np.max(np.abs(U.T @ U - np.eye(dim)))
    return bool(err < tol)
