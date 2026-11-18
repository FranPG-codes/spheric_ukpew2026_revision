"""
exp2_scaling.py — Experimento 2.b: escalado de circuitos Clifford estructurados
con el núcleo nativo, hasta cientos de qubits.

Familias (las de 1.b): GHZ en cadena, cluster 1D, cluster 2D cuadrado, pares de
Bell.  Escribe results_v2/exp2_scaling.csv.

Uso:  SPHERIC_NATIVE=1 python exp2_scaling.py
"""

from __future__ import annotations

import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import run                                                  # noqa: E402
from exp1_clifford import ghz_chain, cluster_1d, cluster_2d, bell_pairs   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results_v2"))
FIELDS = ["family", "n", "shape", "rep", "time_s", "gates", "path_diagonal", "path_x",
          "path_block", "built_block_max", "max_block", "entries", "largest_comp"]


def main():
    os.makedirs(OUT, exist_ok=True)
    f = open(os.path.join(OUT, "exp2_scaling.csv"), "w", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    t0 = time.time()
    ns = [8, 16, 32, 64, 128, 256]
    sides = [3, 4, 6, 8, 11, 16]
    LIMIT = 20.0            # s; si una familia lo supera, no se prueban tamaños mayores
    slow = set()            # (y se omite si el último bloque construido ya es grande)

    def do(fam, n, ops, shape=""):
        if fam in slow:
            return
        r = run(n, ops, seed=rep)
        r.update(family=fam, n=n, shape=shape, rep=rep)
        w.writerow(r)
        f.flush()
        if r["time_s"] > LIMIT or r.get("built_block_max", 0) >= 16:
            slow.add(fam)

    for rep in range(3):
        slow.clear()
        for n in ns:
            for fam, ops in (("ghz_cadena", ghz_chain(n)), ("cluster_1d", cluster_1d(n)),
                             ("pares_bell", bell_pairs(n))):
                do(fam, n, ops)
        for s in sides:
            do("cluster_2d", s * s, cluster_2d(s, s), f"{s}x{s}")
        print(f"2b repetición {rep} hecha", flush=True)
    f.close()
    print(f"terminado en {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
