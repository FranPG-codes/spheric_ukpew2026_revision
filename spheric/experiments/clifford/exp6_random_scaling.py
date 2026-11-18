"""
exp6_random_scaling.py — Experimento 6: escalado de circuitos Clifford aleatorios
{H, S, CNOT} densos (k·N puertas) con los intercambios contiguos activos.

Mismo generador y semillas que 1.a (1000·N + 10·k + semilla).  Se para una
serie (N creciente para un k) cuando la mediana supera LIMIT segundos.
Escribe $RESULTS_DIR/exp6_random_scaling.csv.
"""
import csv
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run, random_clifford                                   # noqa: E402
from spheres import qsimov_core as sdoki, _swap                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results_v6"))
LIMIT = float(os.environ.get("LIMIT", "30"))
NS = [16, 20, 24, 32, 40, 48, 64, 96, 128]
FIELDS = ["n", "k", "seed", "time_s", "entries", "largest_comp", "built_block_max",
          "path_diagonal", "path_x", "path_block", "swaps", "swap_vars_max"]


def main():
    os.makedirs(OUT, exist_ok=True)
    f = open(os.path.join(OUT, "exp6_random_scaling.csv"), "w", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    for k in (4, 8):
        for n in NS:
            ts = []
            for seed in range(3):
                ops = random_clifford(n, k * n, np.random.default_rng(1000 * n + 10 * k + seed))
                _swap.STATS["vars_max"] = 0
                try:
                    o = run(n, ops)
                except MemoryError as e:            # bloque demasiado grande
                    print(f"6 n={n} k={k} semilla={seed} inviable: {e}", flush=True)
                    w.writerow(dict(n=n, k=k, seed=seed, time_s="inf"))
                    ts.append(float("inf"))
                    continue
                ts.append(o["time_s"])
                w.writerow(dict(n=n, k=k, seed=seed, time_s=o["time_s"], entries=o["entries"],
                                largest_comp=o["largest_comp"], built_block_max=o["built_block_max"],
                                path_diagonal=o["path_diagonal"], path_x=o["path_x"],
                                path_block=o["path_block"], swaps=sdoki.STATS["swaps"],
                                swap_vars_max=_swap.STATS["vars_max"]))
                f.flush()
            print(f"6 n={n} k={k} t_med={st.median(ts):.2f} hecho", flush=True)
            if st.median(ts) > LIMIT:
                break
    f.close()


if __name__ == "__main__":
    main()
