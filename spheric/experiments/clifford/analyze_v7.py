"""analyze_v7.py — Resumen del experimento 7 (Clifford + T), configuración por
defecto (results_v7/) frente a la opción para H (results_v7h/)."""
import csv
import os
import statistics as st
from collections import defaultdict

H = os.path.dirname(os.path.abspath(__file__))


def load(d, f):
    p = os.path.join(H, d, f)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def med(rs, c):
    v = [float(r[c]) for r in rs if r.get(c) not in ("", None)]
    return st.median(v) if v else float("nan")


def fmt_t(rs):
    t = [float(r["time_s"]) for r in rs]
    inv = sum(1 for x in t if x == float("inf"))
    m = st.median(t)
    s = "inviable" if m == float("inf") else f"{m:.2f}"
    return s + (f" ({inv} inv.)" if inv else "")


for d in ("results_v7", "results_v7h"):
    print("=" * 20, d)
    g = defaultdict(list)
    for r in load(d, "exp7a_fijo.csv"):
        g[(int(r["k"]), int(r["n"]), int(r["t"]))].append(r)
    print("7a  k  N  t | t_med | entradas | quant | bloque")
    for k in sorted(g):
        rs = g[k]
        print(" ", k, "|", fmt_t(rs), "|", med(rs, "entries"), "|", round(med(rs, "quantized_frac"), 2),
              "|", med(rs, "built_block_max"))
    g = defaultdict(list)
    for r in load(d, "exp7b_fraccion.csv"):
        g[(float(r["f"]), int(r["n"]))].append(r)
    print("7b  f  N | t_med | entradas | bloque | nT")
    for k in sorted(g):
        rs = g[k]
        print(" ", k, "|", fmt_t(rs), "|", med(rs, "entries"), "|", med(rs, "built_block_max"), "|", med(rs, "n_t"))
    g = defaultdict(list)
    for r in load(d, "exp7c_estructurados.csv"):
        g[(r["family"], int(r["n"]), r["param"])].append(r)
    print("7c  familia N param | t_med | entradas | bloque | nT | ok")
    for k in sorted(g):
        rs = g[k]
        print(" ", k, "|", fmt_t(rs), "|", med(rs, "entries"), "|", med(rs, "built_block_max"), "|",
              med(rs, "n_t"), "|", "".join(sorted(set(r["ok"] for r in rs))))
    g = defaultdict(list)
    for r in load(d, "exp7d_capas.csv"):
        g[(r["family"], int(r["n"]), int(r["k"]))].append(r)
    print("7d  familia N k | t_med | entradas | bloque")
    for k in sorted(g):
        rs = g[k]
        print(" ", k, "|", fmt_t(rs), "|", med(rs, "entries"), "|", med(rs, "built_block_max"))
    errs = [float(r["err_doki"]) for f in ("exp7a_fijo.csv", "exp7b_fraccion.csv", "exp7c_estructurados.csv")
            for r in load(d, f) if r.get("err_doki")]
    print("error máx frente a doki:", max(errs), "en", len(errs), "comprobaciones")
