"""
exp1d_control.py — Experimento 1.d: control no Clifford.

Mismos circuitos aleatorios que 1.a (mismas semillas, mismas CNOT en las
mismas posiciones); solo cambian las puertas de un qubit:

  clifford : H y S (línea base, idéntica a 1.a)
  T_f      : cada S se sustituye por T = P(π/4) con probabilidad f
             (f = 0,1 · 0,25 · 0,5 · 1)  → Clifford + T
  generico : H → U(θ, φ, λ) y S → RZ(α) con ángulos aleatorios

La comparación es pareada: cada circuito no Clifford tiene su gemelo
Clifford con la misma estructura de CNOT.

Uso:  python exp1d_control.py [--quick]
Salida: results/exp1d_control.csv
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import random_clifford, run, check_against_doki   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = "--quick" in sys.argv
METRICS = ["time_s", "gates", "path_diagonal", "path_x", "path_block", "built_block_max", "max_block", "mean_block", "entries", "ent_amp",
           "ent_phase", "sector_sign", "max_entries", "largest_comp", "quantized_frac"]


def variant(ops, kind, f, rng):
    out = []
    for o in ops:
        if o[0] == "S":
            if kind == "generico":
                out.append(("RZ", o[1], float(rng.uniform(0, 2 * math.pi))))
            elif kind == "T" and rng.random() < f:
                out.append(("T", o[1]))
            else:
                out.append(o)
        elif o[0] == "H" and kind == "generico":
            a, b, c = rng.uniform(-math.pi, math.pi, 3)
            out.append(("U", o[1], float(a), float(b), float(c)))
        else:
            out.append(o)
    return out


def main():
    ns = [4, 6, 8, 10, 12] if not QUICK else [4, 6]
    ks = [2, 4, 8] if not QUICK else [4]
    seeds = range(10 if not QUICK else 2)
    variants = [("clifford", 0.0), ("T", 0.1), ("T", 0.25), ("T", 0.5), ("T", 1.0),
                ("generico", 1.0)]
    path = os.path.join(os.environ.get("RESULTS_DIR", os.path.join(HERE, "results")), "exp1d_control.csv")
    f = open(path, "w", newline="")
    w = csv.DictWriter(f, fieldnames=["n", "k", "seed", "variant", "f", "n_cnot", "n_nonclifford"]
                       + METRICS + ["err_doki"], extrasaction="ignore")
    w.writeheader()
    t0 = time.time()
    for n in ns:
        for k in ks:
            for seed in seeds:
                rng = np.random.default_rng(1000 * n + 10 * k + seed)       # = 1.a
                base = random_clifford(n, k * n, rng)
                for kind, frac in variants:
                    vr = np.random.default_rng(99991 * seed + 37 * n + k)
                    ops = base if kind == "clifford" else variant(base, kind, frac, vr)
                    r = run(n, ops, seed=seed)
                    r.update(n=n, k=k, seed=seed, variant=kind, f=frac,
                             n_cnot=sum(1 for o in ops if o[0] == "CX"),
                             n_nonclifford=sum(1 for o in ops if o[0] in ("T", "U", "RZ")))
                    r["err_doki"] = check_against_doki(n, ops, r["struct"]) if n <= 10 else ""
                    w.writerow(r)
                    f.flush()
            print(f"1d n={n} k={k} hecho", flush=True)
    f.close()
    print(f"terminado en {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
