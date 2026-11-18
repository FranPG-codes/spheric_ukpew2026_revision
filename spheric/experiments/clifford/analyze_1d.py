"""analyze_1d.py — resumen del control no Clifford (comparación pareada)."""
import csv
import os
import statistics as st
from collections import defaultdict

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
rows = list(csv.DictReader(open(os.path.join(R, "exp1d_control.csv"))))
key = lambda r: (r["variant"], r["f"])
base = {(r["n"], r["k"], r["seed"]): r for r in rows if r["variant"] == "clifford"}

g = defaultdict(list)
for r in rows:
    g[(int(r["n"]), int(r["k"]), r["variant"], float(r["f"]))].append(r)

print("n k variante f | entradas_med | ratio_pareado_med | bloque_med | t_med | quant_min | err_max")
for (n, k, v, f), rs in sorted(g.items()):
    ratios = []
    for r in rs:
        b = base[(r["n"], r["k"], r["seed"])]
        be, e = int(b["entries"]), int(r["entries"])
        ratios.append((e + 1) / (be + 1))
    errs = [float(r["err_doki"]) for r in rs if r["err_doki"]]
    print(n, k, v, f, "|", st.median(int(r["entries"]) for r in rs), "|",
          round(st.median(ratios), 2), "|", st.median(int(r["max_block"]) for r in rs), "|",
          round(st.median(float(r["time_s"]) for r in rs), 4), "|",
          round(min(float(r["quantized_frac"]) for r in rs), 2), "|",
          f"{max(errs):.1e}" if errs else "")

# Agregado global por variante: entradas y bloque, todos los (n, k)
print("\nvariante f | casos | entradas_total | ratio_pareado_med | más_entradas% | menos% | iguales%")
agg = defaultdict(list)
for r in rows:
    agg[(r["variant"], float(r["f"]))].append(r)
for (v, f), rs in sorted(agg.items()):
    more = less = eq = 0
    ratios = []
    for r in rs:
        b = base[(r["n"], r["k"], r["seed"])]
        be, e = int(b["entries"]), int(r["entries"])
        ratios.append((e + 1) / (be + 1))
        more += e > be; less += e < be; eq += e == be
    n = len(rs)
    print(v, f, "|", n, "|", sum(int(r["entries"]) for r in rs), "|", round(st.median(ratios), 2), "|",
          round(100 * more / n), "|", round(100 * less / n), "|", round(100 * eq / n))

# Mayores diferencias (para inspección)
print("\nn=12 k=8 por semilla: clifford / T1 / generico (entradas, bloque)")
for s in range(10):
    vals = []
    for v, f in (("clifford", 0.0), ("T", 1.0), ("generico", 1.0)):
        r = [x for x in g[(12, 8, v, f)] if x["seed"] == str(s)][0]
        vals.append(f"{r['entries']}/{r['max_block']}")
    print(s, vals)
