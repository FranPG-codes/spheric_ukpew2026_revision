"""
exp7_clifford_t.py — Experimento 7: Spheric QSimov con circuitos Clifford + T.

Cuatro familias (todas sobre el núcleo Spheric dentro de QSimov, QRegistry):

  7a  fijo      Clifford aleatorio de 1.a (k·N puertas {H, S, CNOT}) con t puertas
                T insertadas en posiciones y qubits al azar; t = 0, 1, 2, 4, …, 64.
  7b  fraccion  Clifford aleatorio con k = 4 en el que una fracción f de las S se
                cambia por T (como 1.d), escalando N.
  7c  estruct   Circuitos con T localizadas: sumador de Cuccaro (Toffoli
                descompuesta en Clifford + T, entradas en superposición) y
                hidden shift de Bravyi–Gosset con funciones bent de
                Maiorana–McFarland (CCZ descompuesta en Clifford + T).
  7d  capas     Estado Clifford (cluster 1D, cluster 2D, GHZ) seguido de T y
                después H sobre k qubits al azar (medida en base rotada).

Uso:  python exp7_clifford_t.py fijo|fraccion|estruct|capas|all
Escribe $RESULTS_DIR/exp7*.csv.  Una serie (N o t crecientes) se para cuando la
mediana supera LIMIT segundos o una puerta exige un bloque mayor que
SPHERIC_MAX_BLOCK (se anota como inviable).
"""
import csv
import math
import os
import statistics as st
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import run, random_clifford, check_against_doki           # noqa: E402
from exp1_clifford import cluster_1d, cluster_2d, ghz_chain             # noqa: E402
from exp1d_control import variant                                       # noqa: E402
from spheres import qsimov_core as sdoki, _swap                         # noqa: E402

OUT = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results_v7"))
LIMIT = float(os.environ.get("LIMIT", "30"))
DOKI_MAX_N = 12
FIELDS = ["family", "n", "k", "t", "f", "param", "seed", "n_t", "time_s", "entries",
          "largest_comp", "built_block_max", "path_block", "swaps", "quantized_frac",
          "err_doki", "ok"]


# ─── Bloques Clifford + T ────────────────────────────────────────────────────

def ccz(a, b, c):
    """CCZ = Clifford + 7 T (descomposición estándar, T-count 7)."""
    return [("CX", b, c), ("TDG", c), ("CX", a, c), ("T", c), ("CX", b, c),
            ("TDG", c), ("CX", a, c), ("T", b), ("T", c),
            ("CX", a, b), ("T", a), ("TDG", b), ("CX", a, b)]


def toffoli(a, b, c):
    return [("H", c)] + ccz(a, b, c) + [("H", c)]


def insert_t(ops, n, t, rng):
    """Inserta t puertas T en posiciones y qubits al azar."""
    out = list(ops)
    for _ in range(t):
        pos = int(rng.integers(len(out) + 1))
        out.insert(pos, ("T", int(rng.integers(n))))
    return out


def cuccaro_adder(nbits):
    """Sumador de Cuccaro sobre a, b en superposición uniforme.
    Qubits: c0, (b0, a0), (b1, a1), …, z.  Devuelve (n, ops)."""
    c0 = 0
    b = [1 + 2 * i for i in range(nbits)]
    a = [2 + 2 * i for i in range(nbits)]
    z = 2 * nbits + 1
    n = 2 * nbits + 2
    ops = [("H", q) for q in a + b]

    def maj(x, y, w):
        return [("CX", w, y), ("CX", w, x)] + toffoli(x, y, w)

    def uma(x, y, w):
        return toffoli(x, y, w) + [("CX", w, x), ("CX", x, y)]

    ops += maj(c0, b[0], a[0])
    for i in range(1, nbits):
        ops += maj(a[i - 1], b[i], a[i])
    ops.append(("CX", a[-1], z))
    for i in range(nbits - 1, 0, -1):
        ops += uma(a[i - 1], b[i], a[i])
    ops += uma(c0, b[0], a[0])
    return n, ops


def hidden_shift(m, n_ccz, rng):
    """Hidden shift (Bravyi–Gosset) con f(x, y) = x·y ⊕ g(y), g = suma de n_ccz
    monomios cúbicos en y.  n = 2m qubits; el resultado es la base |s⟩.
    Devuelve (n, ops, s)."""
    n = 2 * m
    x = list(range(m))
    y = list(range(m, n))
    tri = [tuple(int(v) for v in rng.choice(m, 3, replace=False)) for _ in range(n_ccz)]
    s = [int(v) for v in rng.integers(0, 2, n)]

    def oracle(cubic_on):
        ops = [("CZ", x[i], y[i]) for i in range(m)]
        for (i, j, k) in tri:
            ops += ccz(cubic_on[i], cubic_on[j], cubic_on[k])
        return ops

    shift = [("X", q) for q in range(n) if s[q]]
    ops = [("H", q) for q in range(n)]
    ops += shift + oracle(y) + shift            # O_f(z ⊕ s)
    ops += [("H", q) for q in range(n)]
    ops += oracle(x)                            # O_{f~}: f~(x, y) = x·y ⊕ g(x)
    ops += [("H", q) for q in range(n)]
    return n, ops, s


# ─── Ejecución ───────────────────────────────────────────────────────────────

def measure(n, ops, seed=0, check=False):
    """Ejecuta y devuelve las métricas (time_s = inf si es inviable)."""
    _swap.STATS["vars_max"] = 0
    try:
        o = run(n, ops, seed=seed)
    except MemoryError:
        return {"time_s": float("inf"), "ok": "inviable"}
    r = {k: o.get(k) for k in ("time_s", "entries", "largest_comp", "built_block_max",
                               "quantized_frac")}
    r["path_block"] = o.get("path_block")
    r["swaps"] = sdoki.STATS["swaps"]
    r["n_t"] = sum(1 for op in ops if op[0] in ("T", "TDG"))
    r["struct"] = o["struct"]
    if check and n <= DOKI_MAX_N:
        r["err_doki"] = check_against_doki(n, ops, o["struct"])
    return r


class Writer:
    def __init__(self, name):
        os.makedirs(OUT, exist_ok=True)
        self.f = open(os.path.join(OUT, name), "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS, extrasaction="ignore")
        self.w.writeheader()

    def row(self, **kw):
        self.w.writerow(kw)
        self.f.flush()


def series_stop(ts):
    return st.median(ts) > LIMIT


def exp_fijo():
    w = Writer("exp7a_fijo.csv")
    for k in (4, 8):
        for n in (12, 16, 20):
            for t in (0, 1, 2, 4, 8, 16, 32, 64):
                ts = []
                for seed in range(5):
                    base = random_clifford(n, k * n, np.random.default_rng(1000 * n + 10 * k + seed))
                    ops = insert_t(base, n, t, np.random.default_rng(777 * seed + t))
                    r = measure(n, ops, seed, check=(seed < 2))
                    ts.append(r["time_s"])
                    r.pop("struct", None)
                    w.row(family="aleatorio_t_fijo", n=n, k=k, t=t, seed=seed, **r)
                print(f"7a k={k} n={n} t={t} t_med={st.median(ts):.2f}", flush=True)
                if series_stop(ts):
                    break


def exp_fraccion():
    w = Writer("exp7b_fraccion.csv")
    k = 4
    for f in (0.0, 0.1, 0.25, 0.5, 1.0):
        for n in (8, 12, 16, 20, 24, 32, 48):
            ts = []
            for seed in range(3):
                base = random_clifford(n, k * n, np.random.default_rng(1000 * n + 10 * k + seed))
                ops = base if f == 0 else variant(base, "T", f, np.random.default_rng(99991 * seed + 37 * n + k))
                r = measure(n, ops, seed, check=(seed == 0))
                ts.append(r["time_s"])
                r.pop("struct", None)
                w.row(family="aleatorio_fraccion_t", n=n, k=k, f=f, seed=seed, **r)
            print(f"7b f={f} n={n} t_med={st.median(ts):.2f}", flush=True)
            if series_stop(ts):
                break


def exp_estruct():
    w = Writer("exp7c_estructurados.csv")
    for nbits in (1, 2, 3, 4, 6, 8, 12, 16):
        n, ops = cuccaro_adder(nbits)
        r = measure(n, ops, 0, check=True)
        r.pop("struct", None)
        w.row(family="sumador_cuccaro", n=n, param=nbits, seed=0, **r)
        print(f"7c sumador bits={nbits} n={n} t={r['time_s']:.2f}", flush=True)
        if r["time_s"] > LIMIT:
            break
    for m in (3, 4, 6, 8, 10, 12, 16):
        for n_ccz in (1, 2, 4, 8):
            ts = []
            for seed in range(3):
                n, ops, s = hidden_shift(m, n_ccz, np.random.default_rng(31 * m + 7 * n_ccz + seed))
                r = measure(n, ops, seed, check=(n <= DOKI_MAX_N))
                ok = r.pop("ok", "")
                if "struct" in r:
                    # Solo la amplitud de |s⟩ (el vector completo no cabe a partir de ~26 qubits)
                    reg = r.pop("struct").reg
                    idx = int("".join(str(b) for b in reversed(s)), 2)   # qubit 0 = bit menos significativo
                    amp = sdoki.registry_get(reg, idx, False, False)
                    ok = "s" if abs(abs(amp) - 1) < 1e-6 else "no"
                ts.append(r["time_s"])
                w.row(family="hidden_shift", n=n, param=n_ccz, seed=seed, ok=ok, **r)
            print(f"7c hidden shift m={m} ccz={n_ccz} t_med={st.median(ts):.2f}", flush=True)
        if series_stop(ts):
            break


def exp_capas():
    w = Writer("exp7d_capas.csv")
    fams = [("cluster_1d", lambda n: (n, cluster_1d(n))),
            ("ghz_cadena", lambda n: (n, ghz_chain(n))),
            ("cluster_2d", lambda n: (n, cluster_2d(int(math.isqrt(n)), int(math.isqrt(n)))))]
    for name, gen in fams:
        for n in (16, 36, 64):
            n, base = gen(n)
            for kk in (0, 1, 2, 4, 8, 16):
                if kk > n:
                    continue
                ts = []
                for seed in range(3):
                    rng = np.random.default_rng(1009 * seed + 31 * kk + n)
                    qs = [int(q) for q in rng.choice(n, kk, replace=False)]
                    ops = base + [("T", q) for q in qs] + [("H", q) for q in qs]
                    r = measure(n, ops, seed)
                    ts.append(r["time_s"])
                    r.pop("struct", None)
                    w.row(family=name, n=n, k=kk, seed=seed, **r)
                print(f"7d {name} n={n} k={kk} t_med={st.median(ts):.2f}", flush=True)
                if series_stop(ts):
                    break


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.time()
    for name, fn in (("fijo", exp_fijo), ("fraccion", exp_fraccion),
                     ("estruct", exp_estruct), ("capas", exp_capas)):
        if which in (name, "all"):
            fn()
    print(f"terminado en {time.time() - t0:.1f} s", flush=True)
