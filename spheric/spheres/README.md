# Spheres — Simulador Cuántico basado en Esferas de Bloch Generalizadas

**Versión:** 0.1.0  
**Autores:** Fernando Cuartero et al. (ReTiCS / UCLM)  
**Fecha:** Septiembre 2026  

---

## Descripción

`spheres` es un simulador de computación cuántica de estados puros de N qubits cuya representación interna no es el statevector complejo de dimensión 2ᴺ, sino la **Forma Normal (NF)** del artículo:

> Piñero et al., *"Extending the Bloch sphere model to an N-qubit system"*

La Forma Normal parametriza cualquier estado puro de N qubits mediante 2ᴺ − 1 esferas de Bloch generalizadas, organizadas jerárquicamente por qubits y sectores de entrelazamiento. Internamente los ángulos se almacenan como enteros de 32 bits (punto fijo), con resolución π/2³¹ ≈ 1.46 × 10⁻⁹ rad.

---

## Fundamento matemático

### Forma Normal

Un estado puro de N qubits se escribe como:

```
A_x = ∏_{i=1}^{N} f_i(x_i | S)
```

donde `S = {j < i : x_j = 1}` es el **sector activo** del qubit `i`, y cada factor es:

```
f_i(0 | S) = σ_i(S) · cos(θ_i(S))
f_i(1 | S) = e^{iφ_i(S)} · sin(θ_i(S))
```

Los ángulos `θ_i(S)` se acumulan de forma sparse:

```
θ_i(S) = θ_{∅,i} + Σ_{∅≠T⊆S} θ_{T,i}
```

- `θ_{∅,i}`: ángulo base del qubit `i` (esfera individual)
- `θ_{T,i}`: ángulo de entrelazamiento del qubit `i` en el sector `T` (esfera de entrelazamiento)
- `φ_i(S)`: fase Z relativa del qubit `i` en el sector `S`
- `σ_i(S)`: signo del sector (±1), permite amplitudes negativas

### Puertas implementadas

| Tipo | Descripción | Complejidad |
|------|-------------|-------------|
| Ry(i, α) | Rotación Y local sobre qubit `i` | O(2^i) peor caso |
| CRy(c→t, α) | Ry controlada (control en \|1⟩) | O(2^t) |
| CRy_multi({c₁,c₂,...}→t, α) | Ry con múltiples controles | O(2^t) |
| Rz(i, φ) | Rotación de fase local | **O(1)** |
| CRz(c→t, φ) | Rz controlada | **O(1)** |
| CRz_multi({c₁,...}→t, φ) | CRz con múltiples controles | **O(1)** |

Las rotaciones Rz son O(1) porque actúan directamente sobre los parámetros de fase de la NF sin necesidad de reconstruir el statevector.

### Implementación de CRz: la regla de dos modificaciones

La puerta CRz(δ) con control `c` y target `t` requiere **dos modificaciones** en la NF para ser exacta:

1. **Modificación del control** (sector sin el control más alto):  
   `phase[c-1] -= encode(δ/2)` (si hay un solo control)  
   `ent_phase[(S_otros, c_max)] -= encode(δ/2)` (si hay varios controles)

2. **Modificación del target** (sector con todos los controles):  
   `ent_phase[(S_todos, t)] += encode(δ)`

El efecto neto es exactamente la matriz CRz:
```
A_{ctrl=1, tgt=0} → A · e^{-iδ/2}
A_{ctrl=1, tgt=1} → A · e^{+iδ/2}
A_{ctrl=0, ...}   → A  (sin cambio)
```

---

## Estructura del paquete

```
spheres/
├── __init__.py        Punto de entrada: NormalForm, Circuit, gates, measure, viz, compare
├── _codec.py          Codec de ángulos (float64 ↔ int32 punto fijo)
├── _engine.py         Motor interno: NormalFormData, build_state, apply_gate, apply_Rz, ...
├── state.py           Clase pública NormalForm
├── gates.py           Descriptores de puertas: Gate (Y) y GateZ (Z)
├── circuit.py         Clase Circuit: secuencia de puertas
├── measure.py         Operaciones de medida: sample, probs, marginal_prob, measure_qubit (colapso)
├── viz.py             Visualización: plot_spheres, plot_probabilities, plot_circuit, ...
├── compare.py         Comparación con simulador de referencia por matrices
├── qsimov_core.py     Núcleo para QSimov: misma interfaz que doki (registry_new, registry_apply, ...)
├── test_qsimov_core.py Núcleo Spheric frente a doki (puertas arbitrarias, medida, join, ...)
├── test_engine_ref.py Motor frente a simulación matricial (H, X, CNOT, CZ, Ry, Rz, ...)
├── test_cnot.py       CNOT en ambos sentidos
├── test_collapse.py   Medida con colapso
├── test_exact_2q.py   Tests de corrección para 2 qubits
├── test_exact_3q.py   Tests de corrección para 3 qubits
├── test_exact_Nq.py   Tests de corrección para N ≥ 4 qubits
├── test_sector_sign.py Tests de signos de sector
├── test_measure.py    Tests de medida
├── benchmark_20q.py   Benchmark para 20 qubits
├── benchmark_100q.py  Benchmark para 100 qubits
└── benchmark_Nscaling.py Escalado con N
```

---

## Instalación y dependencias

Spheric es un paquete independiente (`spheric-qsimov`, nombre de importación
`spheres`).  Desde la carpeta que contiene `pyproject.toml`:

```bash
pip install .                 # solo el simulador de esferas
pip install ".[qsimov]"       # además QSimov y doki, para usarlo como núcleo de QSimov
# Opcional para grafo de entrelazamiento:
pip install networkx
```

---

## Spheric como núcleo de QSimov

`spheres.qsimov_core` implementa la misma interfaz de funciones que `doki`, el
núcleo en C de QSimov.  Las estructuras de QSimov (`QRegistry`, `QSystem`,
`QCircuit`, `QGate`, `Drewom`) funcionan sobre la forma normal de esferas sin
cambiar su código; QSimov solo incluye un módulo de enlace
(`qsimov/cores/sdoki.py`) que importa este paquete.

```python
import qsimov as qj
from qsimov.cores import sdoki                     # = spheres.qsimov_core

r = qj.QRegistry(3, doki=sdoki)                    # o qj.QSystem(3, doki=sdoki)
r = r.apply_gate("H", targets=0)
r = r.apply_gate("X", targets=1, controls=0)
r, bits = r.measure([0])

qj.connectors.qsimovapi.execute(circuito, core="SPHERIC", shots=100)
qj.Drewom(qmachine="spheric").execute(circuito, shots=100)
```

Características del núcleo:

* Admite cualquier puerta de QSimov (matriz de 2^k×2^k, varios targets,
  controles y anticontroles en cualquier posición).  Cada puerta se aplica
  solo sobre la componente entrelazada de los qubits que toca; las puertas
  diagonales de un qubit sin controles cuestan O(1).
* La medida usa la misma regla que doki (resultado 1 si P(1) > tirada) y
  elimina los qubits medidos del registro: con las mismas tiradas se obtienen
  los mismos resultados.
* Conserva la fase global aparte de la forma normal, de modo que
  `get_state()` devuelve las mismas amplitudes que doki (no solo salvo fase).
* Numeración: el id k de QSimov es el bit k del índice (k = 0 el menos
  significativo) y corresponde al qubit N−k de `NormalForm`.  El índice del
  vector de estado es el mismo entero en ambos simuladores.
* `density_matrix()` se calcula delegando en doki.

Ver `demo_qsimov.py`.

### Configuración del núcleo (variables de entorno)

| Variable | Por defecto | Efecto |
| --- | --- | --- |
| `SPHERIC_SWAP` | `1` | CNOT con control posterior al target: intercambios contiguos + CNOT nativa (mejora o iguala todos los casos medidos). |
| `SPHERIC_SWAP_H` | `0` | **Opción A.** H y demás puertas generales sobre un qubit del que dependen otros: se lleva al final de su componente. |
| `SPHERIC_SUFFIX` | `1` | Las puertas no nativas solo rehacen el sufijo de la forma normal desde el target. |
| `SPHERIC_NATIVE_SIMPLIFY` | `1` | Relleno de sectores imposibles tras las puertas nativas. |
| `SPHERIC_MAX_BLOCK` | `22` | Mayor bloque (qubits) que se construye; por encima la puerta lanza `MemoryError`. |
| `SPHERIC_MAX_ENTRIES` | `300000` | Mayor número de entradas de la forma normal; por encima, `MemoryError`. |

**Opción por defecto (B) y opción A.**  Spheric es un simulador de propósito
general, así que por defecto usa la configuración que no empeora ningún tipo
de circuito medido (`SPHERIC_SWAP_H=0`).  **Para circuitos Clifford y
Clifford + T es claramente mejor la opción A** (`SPHERIC_SWAP_H=1`): en las
pruebas de `experiments/clifford` es igual o más rápida en todos ellos, con
ganancias de ×3 a ×18 en los Clifford aleatorios densos y casos que pasan de
inviables a menos de 1 s (hidden shift de 24 qubits, capas T + H sobre 64
qubits).  Su coste es un 15–21 % más de tiempo en circuitos genéricos densos
(puertas U y RZ arbitrarias).

```bash
SPHERIC_SWAP_H=1 python mi_circuito_clifford.py      # opción A
```

---

## Uso rápido

### Estado de Bell |Φ⁺⟩

```python
from spheres import NormalForm, Circuit
from spheres import gates as g

c = Circuit(2)
c.add(g.H(1))
c.add(g.CNOT(1, 2))

psi = c.run()
print(psi.probabilities())
# {'00': 0.5, '01': 0.0, '10': 0.0, '11': 0.5}
```

### Estado GHZ de 3 qubits

```python
c = Circuit(3)
c.add(g.H(1))
c.add(g.CNOT(1, 2))
c.add(g.CNOT(1, 3))

psi = c.run()
print(psi.probabilities())
# {'000': 0.5, '111': 0.5}
```

### Puertas de fase (Rz)

```python
from spheres.gates import Rz, CRz, S, T, Z, CZ
import numpy as np

# Puerta T sobre qubit 1
c = Circuit(2)
c.add(g.H(1))
c.add(T(1))          # Rz(π/4)
c.add(CZ(1, 2))      # CZ exacta: diag(1,1,1,−1)

psi = c.run()
sv = psi.to_statevector()   # numpy array complejo
```

### Medida

```python
from spheres import measure as m

# Muestrear 1000 shots
resultados = m.sample(psi._data_raw, shots=1000, seed=42)

# Probabilidades marginales del qubit 1
p0, p1 = m.marginal_prob(psi._data_raw, 1)

# Valor esperado de Z sobre qubit 1
# P(x₁=0) - P(x₁=1)
print(p0 - p1)
```

### Medida con colapso

`sample()` no modifica el estado.  `measure()` reproduce una medida real:
devuelve un resultado y el estado **colapsado**, sobre el que se pueden seguir
aplicando puertas (medida a mitad de circuito, correcciones clásicas…).

```python
import numpy as np
rng = np.random.default_rng(1)

bit, psi, p = psi.measure(1, rng=rng)    # mide q1 de |Φ⁺⟩
print(bit, p)                            # 0 ó 1, con p = 0.5
print(psi.probabilities())               # {'00': 1.0, ...} ó {'11': 1.0, ...}

bit, psi, p = psi.measure(2, outcome=1)  # post-selección: fuerza el resultado
```

El colapso se calcula sobre la forma normal.  Si θᵢ no depende de los qubits
anteriores, el coste es proporcional al número de entradas dispersas; en otro
caso se recalcula solo la componente entrelazada del qubit, O(|Q|·2^|Q|).
Ejemplos completos en `demo.py`.

### Visualización

```python
from spheres import viz

# Barras de probabilidad
fig = viz.plot_probabilities(psi)
fig.savefig("probs.png")

# Esferas de Bloch generalizadas
fig = viz.plot_spheres(psi)
fig.savefig("spheres.png")

# Diagrama del circuito
fig = viz.plot_circuit(c)
fig.savefig("circuit.png")
```

### Comparación con referencia

```python
from spheres import compare

resultado = compare.compare_circuit(c, verbose=True)
print(f"Error final: {resultado['final_error']:.2e}")
print(f"Fidelidad:   {resultado['final_fidelity']:.10f}")
```

---

## API de referencia

### `NormalForm`

Clase principal que representa un estado puro de N qubits.

#### Constructores

| Método | Descripción |
|--------|-------------|
| `NormalForm.zero(N)` | Estado \|0…0⟩ |
| `NormalForm.product(N, half_angles)` | Estado producto con ángulos individuales |
| `NormalForm.random(N, seed=None)` | Estado producto aleatorio |
| `NormalForm.from_statevector(v, N)` | Extrae NF de un statevector real |

#### Propiedades

| Propiedad | Tipo | Descripción |
|-----------|------|-------------|
| `N` | `int` | Número de qubits |
| `theta` | `dict` | Parámetros θ como `{(frozenset(S), i): float}` |

#### Operaciones

| Método | Descripción |
|--------|-------------|
| `apply_ry(target, alpha, controls={})` | Aplica Ry(alpha) sobre `target` |
| `apply_rz(target, phi, controls={})` | Aplica Rz(phi) sobre `target` — O(1) |
| `apply_cnot(ctrl, tgt)` | CNOT exacta, en ambos sentidos (ctrl < tgt o ctrl > tgt) |
| `apply_cz(q1, q2)` | CZ exacta — O(1) |
| `measure(qubit, rng=None, seed=None, outcome=None)` | Mide `qubit` y colapsa el estado → `(bit, estado, prob)` |
| `to_statevector(canonical=False)` | Vector de amplitudes (longitud 2^N); `canonical=True` elimina la fase global |
| `probabilities()` | Dict `{bitstring: probabilidad}` |
| `prob_array()` | Array de probabilidades |
| `entanglement_graph(tol)` | Grafo de entrelazamiento |
| `entanglement_components(tol)` | Componentes conexas del grafo |
| `active_params(tol)` | Parámetros θ no nulos |
| `n_active_entanglement(tol)` | Número de parámetros de entrelazamiento activos |
| `info(tol)` | Resumen textual del estado |
| `copy()` | Copia del estado |

### `Circuit`

Secuencia ordenada de puertas cuánticas.

```python
c = Circuit(N)
c.add(gate)             # añade una puerta
c.add_many(g1, g2, g3)  # añade varias puertas
c.run(initial=None)     # ejecuta; devuelve NormalForm
c.statevector()         # atajo: run() + to_statevector()
c.depth()               # número de puertas
c.draw()                # representación textual
```

### `gates` — Puertas Y (rotaciones de amplitud)

| Constructor | Descripción |
|-------------|-------------|
| `Ry(target, alpha)` | Rotación Y local |
| `CRy(control, target, alpha)` | Ry controlada (\|1⟩) |
| `C0Ry(control, target, alpha)` | Ry controlada (\|0⟩) |
| `CRy_multi(controls, target, alpha)` | Ry con controles arbitrarios `{q: 0\|1}` |
| `X(target)` | NOT exacta = Ry(π)·Z |
| `H(target)` | Hadamard exacta = Ry(π/2)·Z |
| `CNOT(control, target)` | CNOT exacta = CRy(π)·CZ, en ambos sentidos |

### `gates` — Puertas Z (rotaciones de fase)

| Constructor | Descripción |
|-------------|-------------|
| `Rz(target, phi)` | Rotación de fase local |
| `CRz(control, target, phi)` | Rz controlada (\|1⟩) |
| `CRz_multi(controls, target, phi)` | CRz con múltiples controles `{q: 1}` |
| `S(target)` | Puerta S = Rz(π/2) |
| `T(target)` | Puerta T = Rz(π/4) |
| `Z(target)` | Puerta Z = Rz(π) |
| `CZ(control, target)` | CZ exacta diag(1,1,1,−1), simétrica |

### `measure` — Medida

Las funciones de medida operan directamente sobre `NormalFormData` (`psi._data_raw`):

| Función | Descripción | Complejidad |
|---------|-------------|-------------|
| `prob_qubit1(nf)` | (p₀, p₁) para el qubit 1 | O(1) |
| `prob_conditional(nf, i, S)` | (p₀, p₁) del qubit `i` dado sector `S` | O(2^\|S\|) |
| `marginal_prob(nf, i)` | (p₀, p₁) marginalizando qubits anteriores | O(2^{i-1}) |
| `sample(nf, shots, seed, n_qubits)` | Lista de tuplas de bits medidos | O(shots·k) |
| `probs(nf)` | Distribución completa | O(N·2^N) |
| `measure_qubit(state, i, rng, seed, outcome)` | Medida del qubit `i` con colapso → `(bit, estado, prob)` | ver abajo |

**Técnica "Medir Primero":** Si los qubits de interés ocupan las primeras `k` posiciones del circuito, `sample(nf, shots, n_qubits=k)` evita simular el resto de qubits, reduciendo el coste a O(shots·k).

### `compare` — Validación

| Función | Descripción |
|---------|-------------|
| `statevector_from_circuit(circuit)` | Simula el circuito por matrices |
| `fidelity(state1, state2)` | \|⟨ψ₁\|ψ₂⟩\|² entre dos NormalForm |
| `fidelity_vs_vector(state, v)` | Fidelidad contra un statevector externo |
| `max_amplitude_error(state, v_ref)` | Máximo error de amplitudes |
| `compare_circuit(circuit, verbose)` | Comparación paso a paso con referencia |
| `is_circuit_real_unitary(circuit)` | Verifica que el circuito es unitario |

### `viz` — Visualización

| Función | Descripción |
|---------|-------------|
| `plot_circuit(circuit)` | Diagrama del circuito cuántico |
| `plot_spheres(state)` | 2^N−1 esferas de Bloch de la NF |
| `plot_probabilities(state)` | Barras de probabilidad |
| `plot_entanglement_graph(state)` | Grafo de entrelazamiento (requiere networkx) |

---

## Codec de ángulos: representación int32

Los ángulos se almacenan como enteros de 32 bits con la convención:

```
n = round(α · SCALE / π)    donde SCALE = 2³¹ = 2 147 483 648
α = n · π / SCALE
```

Resolución: `π / 2³¹ ≈ 1.46 × 10⁻⁹ rad ≈ 0.084 mdeg`

Casos exactos:
- `encode(0) = 0`
- `encode(π) = INT32_MIN = -2³¹` (wraparound circular, equivale a -π)
- `encode(π/2)` tiene error < 1.5 × 10⁻⁹ rad

---

## Notas de implementación

### Ordentación de qubits

El qubit 1 es el qubit de **mayor peso** (most significant). El bitstring `|x₁x₂…xₙ⟩` corresponde al índice entero `x₁·2^{N-1} + x₂·2^{N-2} + … + xₙ·2⁰`.

### Restricción de controles en Rz

La NF impone que los controles de Rz deben tener índices **menores** que el target. Esta condición se verifica en tiempo de ejecución; violarla lanza `ValueError`.

Los controles en estado `|0⟩` para Rz (`{q: 0}`) no están implementados (lanzan `NotImplementedError`).

### Fases globales

La NF almacena la fase **relativa** φ entre los componentes `|1⟩` y `|0⟩` de cada qubit en cada sector. La fase global `e^{-iφ/2}` que aplicaría Rz sobre el componente `|0⟩` es físicamente no observable y no se almacena. La verificación de corrección debe hacerse mediante solapamiento cuántico `|⟨ψ_NF|ψ_ref⟩| = 1`, no mediante igualdad de statevectors.

### apply_ry con fases presentes

Cuando existen fases en la NF (`ent_phase` o `phase` no nulos), la función `_apply_gate_2q_exact` detecta este caso (campo `has_local_phase`) y delega en `_apply_gate_nq_exact`, que trabaja con amplitudes complejas. Esto garantiza la corrección de las rotaciones Y en presencia de fases Z previas.

---

## Ejemplos de circuitos estándar

### Estado |+⟩ con fase — T gate

```python
c = Circuit(1)
c.add(g.H(1))      # |+⟩ = (|0⟩ + |1⟩)/√2
c.add(g.T(1))      # (|0⟩ + e^{iπ/4}|1⟩)/√2
psi = c.run()
sv = psi.to_statevector()
# sv ≈ [0.707+0j, 0.5+0.5j]
```

### QFT de 2 qubits

```python
c = Circuit(2)
c.add(g.H(1))
c.add(g.CRz(1, 2, np.pi / 2))   # S controlada
c.add(g.H(2))
# (las puertas SWAP se omiten si no se necesitan)
psi = c.run()
```

### Toffoli (CCX) vía CRy

```python
c = Circuit(3)
c.add(g.CRy_multi({1: 1, 2: 1}, 3, np.pi))   # CCX = CCRy(π)
```

---

## Tests

```bash
python3 spheres/test_exact_2q.py
python3 spheres/test_exact_3q.py
python3 spheres/test_exact_Nq.py
python3 spheres/test_sector_sign.py
python3 spheres/test_measure.py
```

Todos los tests comparan el simulador de esferas con un simulador de referencia por matrices directas.

---

## Benchmarks

```bash
python3 spheres/benchmark_20q.py      # rendimiento a 20 qubits
python3 spheres/benchmark_100q.py     # rendimiento a 100 qubits
python3 spheres/benchmark_Nscaling.py # escalado con N
```

---

## Limitaciones actuales

- **Alcance real + fase**: el simulador implementa la parte real completa (amplitudes) más las fases Z. No implementa amplitudes complejas arbitrarias de entrada (solo a través de Rz).
- **Controles Rz en |0⟩**: no implementados (`NotImplementedError`).
- **Controles con índice ≥ target**: no permitidos en la NF actual.
- **Comparación con referencia**: `compare.py` solo soporta puertas Y para la referencia por matrices; las puertas Z se aplican directamente sobre la NF.

---

## Líneas futuras (no prioritarias)

- **Simulación aproximada con dispersión controlada (jacobiano).** `extract_theta`
  (`_engine.py`) resuelve por Newton-LM con jacobiano analítico la ecuación
  «estado construido con θ = vector objetivo». Como extractor exacto no compite
  con la transformada de Möbius (medido el 3-11-2026: N = 8, 10,5 s frente a
  3 ms; N = 9, 61 s frente a 4 ms) y sigue necesitando las 2ᵐ amplitudes del
  bloque, así que no es una alternativa a las opciones A y B.  La idea a
  explorar es otra: ajustar por mínimos cuadrados solo las entradas que ya
  existen en la forma normal, sin dejar que aparezcan nuevas, para tener una
  simulación aproximada con tamaño acotado (análogo a truncar el enlace en MPS:
  memoria a cambio de exactitud).  Sin probar.  Solo trabaja con estados reales.

---

## Referencias

1. Piñero et al., *"Extending the Bloch sphere model to an N-qubit system"*
2. Cuartero et al., *"Generación de SO(2^N) mediante circuitos reales de N qubits: una continuación"* (notas de trabajo, ReTiCS/UCLM)
