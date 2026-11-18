"""
exp12_cnot_ry500.py — Experimento 12: 500 qubits aleatorios, 100 CNOT
aleatorias (50 hacia delante y 50 hacia atrás, alternadas) y después rotaciones
RY de ángulo aleatorio sobre qubits al azar, en grupos de 10, hasta 100.

Tras las CNOT y tras cada grupo de RY se mide el tiempo y el estado de la
forma normal (entradas, grado máximo, componente mayor).  Se para al llegar a
100 RY, con un grupo de más de GROUP_LIMIT segundos o cuando una puerta supera
los límites de memoria del núcleo.

Uso:  SPHERIC_SWAP_H=0|1 python exp12_cnot_ry500.py [semilla]
Escribe $RESULTS_DIR/exp12_{A|B}.csv (por defecto results_v12/).
"""
import csv
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from spheres import qsimov_core as sdoki, _swap                     # noqa: E402
from spheres._codec import encode                                   # noqa: E402
from spheres._engine import NormalFormData                          # noqa: E402
from exp10_cnot500 import components, max_degree                    # noqa: E402

N = int(os.environ.get("N_QUBITS", "500"))
N_CNOT = int(os.environ.get("N_CNOT", "100"))
N_RY = int(os.environ.get("N_RY", "100"))
GROUP = 10
GROUP_LIMIT = float(os.environ.get("GROUP_LIMIT", "60"))
OUT = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results_v12"))
X = np.array([[0, 1], [1, 0]], dtype=complex)


def ry(a):
    c, s = math.cos(a / 2), math.sin(a / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def main(seed=0):
    cfg = "A" if _swap.ENABLED_H else "B"
    os.makedirs(OUT, exist_ok=True)
    f = open(os.path.join(OUT, f"exp12_{cfg}.csv"), "w", newline="")
    w = csv.DictWriter(f, fieldnames=["config", "fase", "puertas_ry", "time_s", "time_total_s", "entries",
                                      "max_degree", "largest_comp", "n_comps", "path_block", "path_suffix",
                                      "path_swap", "bloque_max", "status"])
    w.writeheader()
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.05, math.pi / 2 - 0.05, N)
    phi = rng.uniform(-math.pi, math.pi, N)
    amp = np.zeros(N, dtype=np.int32)
    ph = np.zeros(N, dtype=np.int32)
    for k in range(N):
        q = sdoki._q(k, N)
        amp[q - 1] = encode(theta[k])
        ph[q - 1] = encode(phi[k])
    reg = sdoki.SphericRegistry(NormalFormData(N=N, amp=amp, phase=ph), 0.0)
    total = 0.0

    def record(fase, nry, dt, status="ok"):
        nf = reg.nf
        lc, nc = components(nf)
        st = sdoki.STATS
        row = dict(config=cfg, fase=fase, puertas_ry=nry, time_s=dt, time_total_s=total,
                   entries=len(nf.ent_amp) + len(nf.ent_phase) + len(nf.sector_sign),
                   max_degree=max_degree(nf), largest_comp=lc, n_comps=nc,
                   path_block=st["bloque"], path_suffix=st["sufijo"], path_swap=st["intercambio"],
                   bloque_max=st["bloque_max"], status=status)
        w.writerow(row)
        f.flush()
        print(f"{cfg} {fase:>8s} (RY {nry:3d}): {dt:8.3f} s, total {total:8.1f} s, entradas {row['entries']}, "
              f"grado {row['max_degree']}, componente {lc}, caminos: bloque {st['bloque']} "
              f"(máx {st['bloque_max']}), sufijo {st['sufijo']}, intercambio {st['intercambio']} "
              f"{'' if status == 'ok' else status}", flush=True)

    print(f"config {cfg}: N = {N}, {N_CNOT} CNOT y hasta {N_RY} RY en grupos de {GROUP}", flush=True)
    sdoki.reset_stats()
    t0 = time.perf_counter()
    for g in range(N_CNOT):
        a, b = (int(x) for x in rng.choice(N, 2, replace=False))
        first, last = sorted((a, b), key=lambda k: sdoki._q(k, N))
        c, t = (first, last) if g % 2 == 0 else (last, first)
        reg = sdoki.registry_apply(reg, X, [t], {c}, set(), -1, False)
    dt = time.perf_counter() - t0
    total += dt
    record("CNOT", 0, dt)

    nry = 0
    while nry < N_RY:
        sdoki.reset_stats()
        qs = [int(q) for q in rng.choice(N, GROUP, replace=False)]
        al = rng.uniform(-math.pi, math.pi, GROUP)
        status = "ok"
        t0 = time.perf_counter()
        for q, a in zip(qs, al):
            try:
                reg = sdoki.registry_apply(reg, ry(a), [q], set(), set(), -1, False)
            except MemoryError as e:
                status = f"inviable: {e}"
                break
            nry += 1
        dt = time.perf_counter() - t0
        total += dt
        record("RY", nry, dt, status)
        if status != "ok" or dt > GROUP_LIMIT:
            print(f"{cfg}: parada con {nry} RY ({'tiempo' if status == 'ok' else status})", flush=True)
            break
    f.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
