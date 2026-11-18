"""
exp10_cnot500.py — Experimento 10: Spheric con un registro de 500 qubits
aleatorios y grupos de 20 CNOT aleatorias (10 hacia delante y 10 hacia atrás,
alternadas).

Cada qubit empieza en cos θ|0⟩ + e^{iφ} sin θ|1⟩ con θ ∈ (0,05; π/2 − 0,05) y
φ ∈ (−π, π] al azar (misma semilla para A y B).  Se mide el tiempo de cada
grupo y el estado de la forma normal tras él.  Se para al llegar a MAX_GROUPS
grupos, cuando un grupo tarda más de GROUP_LIMIT segundos o cuando una puerta
supera los límites de memoria del núcleo (SPHERIC_MAX_BLOCK / SPHERIC_MAX_ENTRIES).

Uso:  SPHERIC_SWAP_H=0|1 python exp10_cnot500.py [semilla]
Escribe $RESULTS_DIR/exp10_cnot500_{A|B}.csv (por defecto results_v10/).
"""
import csv
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from spheres import qsimov_core as sdoki, _swap                     # noqa: E402
from spheres._codec import encode                                   # noqa: E402
from spheres._engine import NormalFormData                          # noqa: E402

N = int(os.environ.get("N_QUBITS", "500"))
MAX_GROUPS = int(os.environ.get("MAX_GROUPS", "200"))
GROUP_LIMIT = float(os.environ.get("GROUP_LIMIT", "60"))
OUT = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results_v10"))
X = np.array([[0, 1], [1, 0]], dtype=complex)
INIT = os.environ.get("INIT", "aleatorio")      # "aleatorio" o "clifford" (control)


def components(nf):
    parent = list(range(nf.N + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for dct in (nf.ent_amp, nf.ent_phase, nf.sector_sign):
        for (S, j) in dct:
            for s in S:
                ra, rb = find(s), find(j)
                if ra != rb:
                    parent[ra] = rb
    sizes = {}
    for q in range(1, nf.N + 1):
        r = find(q)
        sizes[r] = sizes.get(r, 0) + 1
    return max(sizes.values()), len(sizes)


def max_degree(nf):
    return max((len(S) for dct in (nf.ent_amp, nf.ent_phase, nf.sector_sign) for (S, _) in dct),
               default=0)


def main(seed=0):
    cfg = "A" if _swap.ENABLED_H else "B"
    os.makedirs(OUT, exist_ok=True)
    suf = "" if INIT == "aleatorio" else "_" + INIT
    f = open(os.path.join(OUT, f"exp10_cnot500_{cfg}{suf}.csv"), "w", newline="")
    w = csv.DictWriter(f, fieldnames=["config", "group", "cnots", "time_group_s", "time_total_s",
                                      "t_forward_s", "t_backward_s", "entries", "max_degree",
                                      "largest_comp", "n_comps", "swaps_group", "swap_vars_max",
                                      "status"])
    w.writeheader()
    rng = np.random.default_rng(seed)
    if INIT == "clifford":
        # control: cada qubit en uno de los 6 estados estabilizadores de un qubit
        k6 = rng.integers(0, 6, N)
        theta = np.array([(0, math.pi / 2, math.pi / 4, math.pi / 4, math.pi / 4, math.pi / 4)[k] for k in k6])
        phi = np.array([(0, 0, 0, math.pi, math.pi / 2, -math.pi / 2)[k] for k in k6])
    else:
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
    print(f"config {cfg} (inicio {INIT}): N = {N}, hasta {MAX_GROUPS} grupos de 20 CNOT", flush=True)
    for gidx in range(1, MAX_GROUPS + 1):
        sdoki.reset_stats()
        _swap.STATS["vars_max"] = 0
        tf = tb = 0.0
        status = "ok"
        for g in range(20):
            a, b = (int(x) for x in rng.choice(N, 2, replace=False))
            first, last = sorted((a, b), key=lambda k: sdoki._q(k, N))
            c, t = (first, last) if g % 2 == 0 else (last, first)
            t0 = time.perf_counter()
            try:
                reg = sdoki.registry_apply(reg, X, [t], {c}, set(), -1, False)
            except MemoryError as e:
                status = f"inviable: {e}"
                break
            dt = time.perf_counter() - t0
            if g % 2 == 0:
                tf += dt
            else:
                tb += dt
        tg = tf + tb
        total += tg
        nf = reg.nf
        lc, nc = components(nf)
        row = dict(config=cfg, group=gidx, cnots=20 * gidx, time_group_s=tg, time_total_s=total,
                   t_forward_s=tf, t_backward_s=tb,
                   entries=len(nf.ent_amp) + len(nf.ent_phase) + len(nf.sector_sign),
                   max_degree=max_degree(nf), largest_comp=lc, n_comps=nc,
                   swaps_group=sdoki.STATS["swaps"], swap_vars_max=_swap.STATS["vars_max"],
                   status=status)
        w.writerow(row)
        f.flush()
        print(f"{cfg} grupo {gidx:3d}: {tg:7.3f} s (delante {tf:.3f}, atrás {tb:.3f}), total {total:7.1f} s, "
              f"entradas {row['entries']}, grado {row['max_degree']}, componente {lc}, "
              f"intercambios {row['swaps_group']} (vars ≤ {row['swap_vars_max']}) {status if status != 'ok' else ''}",
              flush=True)
        if status != "ok" or tg > GROUP_LIMIT:
            print(f"{cfg}: parada en el grupo {gidx} ({'tiempo' if status == 'ok' else status})", flush=True)
            break
    f.close()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
