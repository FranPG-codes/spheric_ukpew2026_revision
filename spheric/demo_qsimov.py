"""
demo_qsimov.py — Spheric como núcleo de QSimov.

Los mismos programas de QSimov (QSystem, QRegistry, QCircuit, Drewom) se
ejecutan con el núcleo original (doki, vector de estado en C) y con el
núcleo Spheric (forma normal de esferas), sin cambiar el código: solo se
elige el núcleo.

Requiere:  pip install qsimov doki-Mowstyl  y este paquete (spheric-qsimov)
con la versión de QSimov que incluye qsimov/cores/sdoki.py.

Ejecutar:  python demo_qsimov.py
"""

import numpy as np
import doki
import qsimov as qj
from qsimov.cores import sdoki
from qsimov.connectors import qsimovapi

np.set_printoptions(precision=4, suppress=True)
CORES = {"doki": doki, "spheric": sdoki}


def titulo(t):
    print("\n" + "═" * 72 + "\n" + t + "\n" + "═" * 72)


# ─────────────────────────────────────────────────────────────────────────────
titulo("1. Misma API, dos núcleos: estado GHZ de 4 qubits con QRegistry")

for nombre, core in CORES.items():
    r = qj.QRegistry(4, doki=core)
    r = r.apply_gate("H", targets=0)
    for k in range(3):
        r = r.apply_gate("X", targets=k + 1, controls=k)
    print(f"{nombre:8s}", r.get_state())

# ─────────────────────────────────────────────────────────────────────────────
titulo("2. Puertas arbitrarias, controles y anticontroles")

rng = np.random.default_rng(7)
ops = [("U(0.3,1.2,-0.7)", dict(targets=0)),
       ("SWAP", dict(targets=[0, 2])),
       ("RY(1.1)", dict(targets=1, controls=2)),
       ("RX(0.4)", dict(targets=2, anticontrols=0)),
       ("SqrtX", dict(targets=0, controls=1)),
       ("iSWAP", dict(targets=[1, 2])),
       ("ZZ(0.6)", dict(targets=[0, 1])),
       (f"P({np.pi / 4})", dict(targets=1))]          # puerta T
estados = {}
for nombre, core in CORES.items():
    r = qj.QRegistry(3, doki=core)
    for g, kw in ops:
        r = r.apply_gate(g, **kw)
    estados[nombre] = r.get_state()
    print(f"{nombre:8s}", estados[nombre])
print("diferencia máxima:", np.max(np.abs(estados["doki"] - estados["spheric"])))

# ─────────────────────────────────────────────────────────────────────────────
titulo("3. Lo que guarda Spheric: la forma normal en lugar de 2^N amplitudes")

r = qj.QRegistry(6, doki=sdoki)
r = r.apply_gate("H", targets=5)
r = r.apply_gate("X", targets=4, controls=5)        # par de Bell en q5–q4
r = r.apply_gate("RY(0.8)", targets=2)              # q2 en superposición, sin entrelazar
nf = r.reg.nf                                        # NormalFormData
print("Registro Spheric:", r.reg)
print("Parámetros de entrelazamiento (ent_amp):", len(nf.ent_amp),
      " — un vector de estado necesitaría", 2 ** 6, "amplitudes")

# ─────────────────────────────────────────────────────────────────────────────
titulo("4. Medida: mismas tiradas → mismos resultados en ambos núcleos")

for nombre, core in CORES.items():
    r = qj.QRegistry(3, doki=core)
    r = r.apply_gate("RY(1.9)", targets=0)
    r = r.apply_gate("X", targets=1, controls=0)
    r = r.apply_gate("H", targets=2, controls=1)
    for tirada in (0.2, 0.8):
        r2, bits = r.measure([0], random_generator=lambda: tirada)
        print(f"{nombre:8s} tirada {tirada}: medir q0 → {bits}   "
              f"quedan {r2.num_qubits} qubits:", r2.get_state())

# ─────────────────────────────────────────────────────────────────────────────
titulo("5. Teleportación con QCircuit: medida y correcciones clásicas")


def teleportacion(gate):
    qc = qj.QCircuit(3, 2, "Teleportation", ancilla=(0, 0))
    qc.add_operation("H", targets=[1])
    qc.add_operation("X", targets=[2], controls=[1])
    qc.add_operation(gate, targets=0)
    qc.add_operation("X", targets=1, controls=0)
    qc.add_operation("H", targets=[0])
    qc.add_operation("MEASURE", targets=(0, 1), outputs=(0, 1))
    qc.add_operation("X", targets=2, c_controls=1)
    qc.add_operation("Z", targets=2, c_controls=0)
    return qc


gate = "U(1.234,0.567,-2.1)"
esperado = qj.QRegistry(1, doki=sdoki).apply_gate(gate).get_state()
res = qsimovapi.execute(teleportacion(gate), core="SPHERIC", shots=8,
                        use_system=True, return_struct=True)
for sistema, clasicos in res:
    recibido = sistema.regs[sistema.qubitMap[2]][0].get_state()
    fid = abs(np.vdot(esperado, recibido)) ** 2
    print(f"bits clásicos {clasicos}   fidelidad {fid:.10f}")

# ─────────────────────────────────────────────────────────────────────────────
titulo("6. Drewom: elegir la máquina por nombre")

for maquina in ("doki", "spheric"):
    ex = qj.Drewom(qmachine=maquina, extra={"use_system": True})
    print(f"{maquina:8s}", ex.execute(teleportacion(gate), shots=5))
