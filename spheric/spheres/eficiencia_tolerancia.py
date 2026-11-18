"""
eficiencia_tolerancia.py — Mide la eficiencia del criterio de tolerancia en
unidades (test_cnot_aleatorio.spheres_match):

  · holgura: diferencia observada / tolerancia, en casos correctos (debe ser < 1);
  · sensibilidad: se introduce un error conocido en el cálculo de Spheric y se
    mira si el criterio lo detecta (y si lo detecta la comparación de vectores
    a 10⁻⁶):
      - el ángulo de una RY desviado δ rad (δ = 10⁻⁸, 10⁻⁷, 10⁻⁶, 10⁻⁵);
      - una CNOT omitida.

Uso:  python -m spheres.eficiencia_tolerancia [semillas] [N]
"""
import math
import sys
import time

import numpy as np

import doki
from spheres import qsimov_core as sdoki, _swap
from spheres.test_cnot_aleatorio import (X, random_spheres, product_vector, spheric_from_spheres,
                                         cnot_sequence, spheres_match, UNIT)
from spheres.test_cnot_ry import ry


def spheric(theta, phi, ops, alphas, h, delta=0.0, drop=None, k_pert=0):
    _swap.ENABLED_H = h
    r = spheric_from_spheres(theta, phi)
    for g, (c, t) in enumerate(ops):
        if g != drop:
            r = sdoki.registry_apply(r, X, [t], {c}, set(), -1, False)
    for k in range(len(theta)):
        a = alphas[k] + (delta if k == k_pert else 0.0)
        r = sdoki.registry_apply(r, ry(a), [k], set(), set(), -1, False)
    _swap.ENABLED_H = False
    return r


def main(seeds=10, n=12):
    ratios = {"θ doki-B": [], "φ doki-B": [], "θ doki-A": [], "φ doki-A": [], "θ A-B": [], "φ A-B": []}
    passes = 0
    total = 0
    detect = {}
    t_chk = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        theta, phi = random_spheres(n, rng)
        ops = cnot_sequence(n, 20, rng)
        alphas = rng.uniform(-math.pi, math.pi, n)
        rd = doki.registry_new_data(n, list(product_vector(theta, phi)), False)
        gx = doki.gate_new(1, X.tolist(), False)
        for c, t in ops:
            rd = doki.registry_apply(rd, gx, [t], {c}, set(), -1, False)
        for k in range(n):
            rd = doki.registry_apply(rd, doki.gate_new(1, ry(alphas[k]).tolist(), False), [k], set(), set(), -1, False)
        v = np.array([doki.registry_get(rd, i, False, False) for i in range(1 << n)])
        ext = sdoki.registry_new_data(n, v)
        G = len(ops) + n
        rB = spheric(theta, phi, ops, alphas, False)
        rA = spheric(theta, phi, ops, alphas, True)
        t0 = time.perf_counter()
        mB = spheres_match(ext, rB, G)
        t_chk.append(time.perf_counter() - t0)
        mA = spheres_match(ext, rA, G)
        mAB = spheres_match(rA, rB, 2 * G, ref=ext)
        for lab, m in (("doki-B", mB), ("doki-A", mA), ("A-B", mAB)):
            ratios[f"θ {lab}"].append(m["dth"] / m["tol_th"])
            ratios[f"φ {lab}"].append(m["dph"] / m["tol_ph"])
            total += 1
            passes += m["ok"]
        # sensibilidad (sobre B y sobre A)
        cases = [("RY δ=1e-8", 1e-8, None), ("RY δ=1e-7", 1e-7, None), ("RY δ=1e-6", 1e-6, None),
                 ("RY δ=1e-5", 1e-5, None), ("CNOT omitida", 0.0, 7)]
        kp = int(rng.integers(n))
        for name, d, drop in cases:
            for h in (False, True):
                r = spheric(theta, phi, ops, alphas, h, delta=d, drop=drop, k_pert=kp)
                m = spheres_match(ext, r, G)
                ev = float(np.max(np.abs(r.statevector() - v)))
                key = (name, "A" if h else "B")
                det = detect.setdefault(key, [0, 0, 0, []])
                det[0] += (not m["ok"])
                det[1] += ev > 1e-6
                det[2] += 1
                det[3].append(max(m["dth"] / m["tol_th"], m["dph"] / m["tol_ph"]))
        print(f"semilla {seed} hecha", flush=True)
    print(f"\nN = {n}, {seeds} semillas, {G} puertas por circuito, tolerancia θ = 2 u/puerta, φ = θ·κ")
    print(f"Casos correctos aceptados: {passes}/{total}")
    for k, v in ratios.items():
        print(f"  holgura {k:9s}: máx {max(v):.2f}, mediana {np.median(v):.2f} (fracción de la tolerancia usada)")
    print("Errores introducidos: detectados por el criterio de esferas / por el vector a 1e-6 (de n casos), cociente máx/mín")
    for (name, cfg), (d1, d2, nn, rr) in detect.items():
        print(f"  {name:13s} {cfg}: esferas {d1}/{nn}, vector {d2}/{nn}, observado/tolerancia {min(rr):.2f}–{max(rr):.2f}")
    print(f"Coste de la comprobación de esferas: {np.median(t_chk) * 1000:.0f} ms por par (mediana)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10, int(sys.argv[2]) if len(sys.argv) > 2 else 12)
