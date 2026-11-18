"""
spheres — Simulador de computador cuántico basado en el modelo de esferas de Bloch.

Referencia teórica
------------------
Piñero et al., "Extending the Bloch sphere model to an N-qubit system".
Cuartero et al., "Generación de SO(2^N) mediante circuitos reales de N qubits:
                   una continuación" (notas de trabajo).

Alcance actual
--------------
Parte REAL del modelo (rotaciones Y, amplitudes) más fases Z (rotaciones Z).
Cada qubit en cada sector tiene ángulo θ (Y) y fase φ (Z), ambos implementados.

Uso rápido
----------
    from spheres import NormalForm, Circuit
    from spheres import gates as g
    from spheres import measure as m
    from spheres import viz

    # Bell state |Φ+⟩ = (|00⟩ + |11⟩) / √2
    c = Circuit(2)
    c.add(g.H(1))
    c.add(g.CNOT(1, 2))

    psi = c.run()                    # NormalForm del estado final
    print(psi.probabilities())       # {'00': 0.5, '11': 0.5}
    print(m.expectation_z(psi, 1))   # ≈ 0.0

    fig = viz.plot_probabilities(psi)
    fig.savefig("bell.png")
"""

from .state import NormalForm
from .circuit import Circuit
from . import gates
from . import measure
from . import viz
from . import compare

__all__ = [
    "NormalForm",
    "Circuit",
    "gates",
    "measure",
    "viz",
    "compare",
]

__version__ = "0.3.0"
__author__ = "Fernando Cuartero et al. (ReTiCS / UCLM)"
__description__ = "Simulador cuántico basado en el modelo de esferas de Bloch generalizado"
