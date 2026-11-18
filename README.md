# Spheric QSimov — paquete de revisión del artículo UKPEW 2026

*Performance of a Sphere-Based Quantum Simulator on Sparsely Entangled Circuits*

Contiene todo lo necesario para instalar el simulador, ejecutar sus tests y reproducir los experimentos y figuras del artículo.

```
spheric_ukpew2026_revision/
├── README.md               este archivo
├── requirements.txt        versiones exactas usadas
├── spheric/                paquete spheric-qsimov 0.3.0 (núcleo, tests y experimentos Clifford anteriores)
│   ├── pyproject.toml
│   └── spheres/            motor (_engine, _native, _swap, _simplify, qsimov_core, …) y test_*.py
├── ukpew_experiments/      scripts de los experimentos E1–E6 del artículo
│   └── results/            datos brutos, registros, resumen y figuras obtenidas
└── paper/                  fuente LaTeX del borrador y PDF compilado
```

## 1. Instalación

Probado con Python 3.13 en Linux (VM de 2 núcleos Intel Xeon 2,1 GHz, 7 GB RAM).

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install ./spheric            # instala el paquete «spheres»
```

`pyproject.toml` declara `qsimov>=5.2` como dependencia opcional, pero la última versión disponible en PyPI al ejecutar fue la 5.1.3, con la que pasan los tests de `qsimov_core`.

## 2. Tests del motor

Hay dos tipos de tests: los compatibles con pytest y los que se ejecutan como script (imprimen su propio resumen). Desde `spheric/`:

```bash
cd spheric
python -m pytest -q spheres/test_cnot.py spheres/test_collapse.py spheres/test_exact_2q.py \
       spheres/test_exact_3q.py spheres/test_measure.py spheres/test_qsimov_core.py \
       spheres/test_sector_sign.py
for t in test_exact_Nq test_engine_ref test_native test_swap test_cnot_aleatorio test_cnot_ry; do
    python -m spheres.$t
done
```

Resultado en la ejecución de referencia (5–7 nov 2026):

| Test | Modo | Resultado |
|---|---|---|
| test_cnot | pytest | 3/3 OK |
| test_collapse | pytest | 5/5 OK |
| test_exact_2q | pytest | 11/11 OK |
| test_exact_3q | pytest | 15/15 OK |
| test_measure | pytest | 14/14 OK |
| test_qsimov_core | pytest | 3/3 OK |
| test_sector_sign | pytest | 10/10 OK |
| test_exact_Nq | script | TODOS OK (con pytest da 8 OK y 1 error de recolección: una función auxiliar con nombre `test_…` que recibe parámetros) |
| test_engine_ref | script | 600/600 OK |
| test_native | script | 400/400 OK (error máx 1,9·10⁻⁹) |
| test_swap | script | 300/300 OK |
| test_cnot_aleatorio | script | 5/5 semillas OK |
| test_cnot_ry | script | **Atención:** el vector de estado coincide con doki (error ≤ 7·10⁻¹⁰), pero la comparación de ángulos de las esferas marca FALLO por superar la tolerancia (Δθ 136–281 unidades frente a 80–160). Además tarda más de 4 min por semilla (N = 20, ~2,6·10⁵ entradas). Se interrumpió tras la primera semilla. |

El caso de `test_cnot_ry` debe revisarse: el estado es correcto, pero la forma normal obtenida no coincide con la de referencia dentro de la tolerancia, lo que apunta a una diferencia en la elección de valores canónicos en sectores de probabilidad nula o a una tolerancia demasiado estricta para ~2,6·10⁵ entradas.

## 3. Experimentos del artículo (sección 5)

Todos los experimentos usan la **opción B** (configuración por defecto, `SPHERIC_SWAP_H=0`; `rp.py` lo fija y lo comprueba). Ejecutar desde `ukpew_experiments/`. Cada ejecución corre en un proceso nuevo con semilla fija.

| Script | Qué hace | Tiempo aprox. (2 núcleos) |
|---|---|---|
| `rp.py` | Generador de circuitos RP(N, α, G, τ) y ejecución de uno: `python rp.py '{"N":1000,"alpha":0.2,"seed":0}'` | segundos–minutos |
| `driver.py` | Lanza E1/E2 (barrido), E3 (escalado), E4 (tipo de puerta) y E6 (inverso), 2 procesos en paralelo → `results.jsonl` | ~75 min |
| `cmp.py`, `e5.py` | E5: comparación con Qiskit Aer MPS y MQT DDSIM (1D y pares aleatorios, timeout 60 s) y fidelidad frente a Aer (N ≤ 20) → `e5.jsonl` | ~25 min |
| `mc.py` | Monte Carlo del modelo: curvas de viabilidad (fig. 1a) y criterio de entradas → `mc.json` | ~10 min |
| `mc2.py` | Monte Carlo de la tabla 2 (α_max con C_max ≤ 17) | ~10 min |
| `analyze.py` | Resumen de todos los resultados (incluye la predicción por instancia de E2) | ~1 min |
| `figs.py` | Figuras 1 y 2 del artículo (`fig_model.pdf`, `fig_scaling.pdf`) | ~1 min |
| `inv.py` | Magnitud de las entradas residuales tras circuito + inverso: `python inv.py 1000 0` | ~10 s |

**Importante:** `driver.py` continúa ejecuciones previas (salta las que ya están en `results.jsonl` del directorio actual). Para reproducir desde cero, ejecutar en un directorio sin `results.jsonl`. Los resultados obtenidos están en `results/`; para regenerar figuras y resumen sin repetir los experimentos, copiar `results/results.jsonl`, `results/e5.jsonl` y `results/mc.json` al directorio de los scripts y ejecutar `analyze.py` y `figs.py`.

Orden recomendado para reproducir todo:

```bash
cd ukpew_experiments
python driver.py          # E1–E4, E6
python e5.py              # E5
python mc.py              # curvas del modelo
python mc2.py             # tabla 2
python analyze.py > summary.txt
python figs.py
```

Notas:

- Siete ejecuciones de E1/E2 terminaron por falta de memoria (OOM) en la máquina de 7 GB al construir bloques de 20 o más qubits; en el JSON aparecen como `error:IndexError` y en el artículo como «out of memory». En una máquina con más memoria pueden acabar en el límite de entradas en lugar de por OOM.
- En E5, el caso de fidelidad N = 20, α = 1 superó el límite de 5 GB impuesto al proceso y detuvo el bucle de fidelidad (24 casos completados).
- Los tiempos dependen de la máquina; los resultados estructurales (componentes, entradas y viabilidad) no.

## 4. Resultados principales (para contrastar)

- E1: en las 78 ejecuciones completadas, componentes de la forma normal = componentes del grafo de interacción; entradas = Σ 2(2^k − k − 1) con error ≤ 2,4 %.
- E2: la predicción por instancia (entradas predichas ≤ 3·10⁵) acierta 125/125.
- E3: T(N) ∝ N^2,1–2,2; N = 10⁴, α = 0,2: 250–375 s, ≤ 234 MB.
- E4: CX, CZ y CH dan las mismas componentes y entradas; tiempos medianos (N = 10³, α = 0,3): 14,0 / 7,9 / 9,4 s.
- E5: con pares aleatorios, DDSIM supera 60 s desde 30–40 qubits y Aer MPS desde 100; Spheric, 2,2 s con 10³ qubits. En 1D, MPS y DDSIM son más rápidos.
- E6: fidelidad 1 − F < 10⁻¹⁴ (N ≤ 20); circuito + inverso: error ≤ 1,5·10⁻⁷ rad (amplitud) y ≤ 9·10⁻⁶ rad (fase); quedan entradas residuales ≤ 3·10⁻⁷ rad sin eliminar.

## 5. Otros avisos

- `spheric/experiments/clifford/exp10_sonda_aer.py` contiene una ruta absoluta (`/home/claude/spheric/...`) de la máquina original; hay que ajustarla para ejecutarlo.
- El borrador del artículo (`paper/`) aún no tiene resumen, introducción, sección 8 ni agradecimientos.
