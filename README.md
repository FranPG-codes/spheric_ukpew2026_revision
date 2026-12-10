# Spheric QSimov — UKPEW 2026 Revision Package

*Performance of a Sphere-Based Quantum Simulator on Sparsely Entangled Circuits*

Code, test suite, and benchmark scripts to install the simulator and reproduce the experimental results and figures.

```
spheric_ukpew2026_revision/
├── README.md               this file
├── requirements.txt        exact package versions used
├── spheric/                spheric-qsimov 0.3.0 package (core engine, tests, and earlier Clifford experiments)
│   ├── pyproject.toml
│   └── spheres/            simulator engine (_engine, _native, _swap, _simplify, qsimov_core, …) and test_*.py
└── ukpew_experiments/      benchmark scripts (E1–E6), raw data, logs, summaries, and generated figures
```

## 1. Installation

Tested with Python 3.13 on Linux (2-core Intel Xeon 2.1 GHz VM, 7 GB RAM).

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
pip install ./spheric            # installs the "spheres" package
```

`pyproject.toml` lists `qsimov>=5.2` as an optional dependency, though the latest version available on PyPI at the time of execution was 5.1.3, which passes the `qsimov_core` tests.

## 2. Engine Tests

There are two sets of tests: those compatible with `pytest` and standalone scripts that print their own summaries. From `spheric/`:

```bash
cd spheric
python -m pytest -q spheres/test_cnot.py spheres/test_collapse.py spheres/test_exact_2q.py \
       spheres/test_exact_3q.py spheres/test_measure.py spheres/test_qsimov_core.py \
       spheres/test_sector_sign.py
for t in test_exact_Nq test_engine_ref test_native test_swap test_cnot_aleatorio test_cnot_ry; do
    python -m spheres.$t
done
```

Results from the reference run (Nov 5–7, 2026):

| Test | Mode | Result |
|---|---|---|
| test_cnot | pytest | 3/3 OK |
| test_collapse | pytest | 5/5 OK |
| test_exact_2q | pytest | 11/11 OK |
| test_exact_3q | pytest | 15/15 OK |
| test_measure | pytest | 14/14 OK |
| test_qsimov_core | pytest | 3/3 OK |
| test_sector_sign | pytest | 10/10 OK |
| test_exact_Nq | script | ALL OK (under pytest: 8 passed and 1 collection error due to a helper function named `test_…` that takes arguments) |
| test_engine_ref | script | 600/600 OK |
| test_native | script | 400/400 OK (max error 1.9 × 10⁻⁹) |
| test_swap | script | 300/300 OK |
| test_cnot_aleatorio | script | 5/5 seeds OK |
| test_cnot_ry | script | **Warning:** the state vector matches `doki` (error ≤ 7 × 10⁻¹⁰), but the sphere angle check reports FAIL due to exceeding the tolerance (Δθ 136–281 units vs. 80–160). It also takes over 4 min per seed (N = 20, ~2.6 × 10⁵ entries) and was stopped after the first seed. |

`test_cnot_ry` needs further inspection: the underlying quantum state is exact, but the resulting normal form deviates from the reference beyond tolerance. This likely points to a difference in canonical value choices within zero-probability sectors or an overly tight tolerance for ~2.6 × 10⁵ entries.

## 3. Benchmarks and Experiments

All experiments use **Option B** (default configuration, `SPHERIC_SWAP_H=0`; `rp.py` enforces and verifies this). Run all commands from `ukpew_experiments/`. Each run executes in a fresh process with a fixed seed.

| Script | Description | Approx. time (2 cores) |
|---|---|---|
| `rp.py` | RP(N, α, G, τ) circuit generator and single-instance runner: `python rp.py '{"N":1000,"alpha":0.2,"seed":0}'` | seconds–minutes |
| `driver.py` | Runs E1/E2 (parameter sweep), E3 (scaling), E4 (gate type), and E6 (inverse) → `results.jsonl` | ~75 min |
| `cmp.py`, `e5.py` | E5: benchmark against Qiskit Aer MPS and MQT DDSIM (1D and random pairs, 60 s timeout) and fidelity check vs. Aer (N ≤ 20) → `e5.jsonl` | ~25 min |
| `mc.py` | Monte Carlo simulation for feasibility curves and the entry-count criterion → `mc.json` | ~10 min |
| `mc2.py` | Monte Carlo simulation for the single-component threshold (`α_max` with `C_max ≤ 17`) | ~10 min |
| `analyze.py` | Summary of all results (including per-instance predictions for E2) | ~1 min |
| `figs.py` | Generates the summary plots (`fig_model.pdf`, `fig_scaling.pdf`) | ~1 min |
| `inv.py` | Magnitude of residual entries after circuit + inverse: `python inv.py 1000 0` | ~10 s |

**Important:** `driver.py` resumes previous runs by skipping instances already recorded in `results.jsonl` in the working directory. To run from scratch, execute it in a directory without `results.jsonl`. To regenerate the plots and summary without re-running the benchmarks, keep `results.jsonl`, `e5.jsonl`, and `mc.json` in `ukpew_experiments/` and run `analyze.py` and `figs.py`.

Recommended execution order:

```bash
cd ukpew_experiments
python driver.py          # E1–E4, E6
python e5.py              # E5
python mc.py              # feasibility curves
python mc2.py             # component-size thresholds
python analyze.py > summary.txt
python figs.py
```

Notes:

- Seven E1/E2 runs ran out of memory (OOM) on the 7 GB VM while building blocks of 20 or more qubits; they appear as `error:IndexError` in the JSON output. On a machine with more RAM, they hit the entry-count limit instead.
- In E5, the N = 20, α = 1 fidelity case exceeded the 5 GB process limit and stopped the fidelity loop (24 cases completed).
- Wall-clock times depend on hardware; structural metrics (connected components, entry counts, and feasibility) do not.

## 4. Reference Results

- **E1:** across all completed runs, normal-form components match the interaction graph components; entry count = Σ 2(2^k − k − 1) within ≤ 2.4% error.
- **E2:** the per-instance criterion (predicted entries ≤ 3 × 10⁵) achieves 125/125 accuracy.
- **E3:** T(N) ∝ N^(2.1–2.2); at N = 10⁴, α = 0.2: 250–375 s, ≤ 234 MB.
- **E4:** CX, CZ, and CH yield identical components and entry counts; median runtimes (N = 10³, α = 0.3): 14.0 / 7.9 / 9.4 s.
- **E5:** on random qubit pairs, DDSIM exceeds the 60 s timeout starting at 30–40 qubits and Aer MPS at 100 qubits; Spheric takes 2.2 s at 10³ qubits. On 1D topologies, MPS and DDSIM are faster.
- **E6:** infidelity 1 − F < 10⁻¹⁴ (N ≤ 20); circuit + inverse: error ≤ 1.5 × 10⁻⁷ rad (amplitude) and ≤ 9 × 10⁻⁶ rad (phase), leaving unpruned residual entries ≤ 3 × 10⁻⁷ rad.

## 5. Additional Notes

- `spheric/experiments/clifford/exp10_sonda_aer.py` contains a hardcoded local path that must be updated before running.
