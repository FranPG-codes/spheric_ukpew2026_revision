"""Tiempo por puerta frente al bloque máximo |Q| (experimento 1.a, todas las ejecuciones)."""
import csv
import os
import statistics as st
from collections import defaultdict

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
rows = list(csv.DictReader(open(os.path.join(R, "exp1a_random.csv"))))
g = defaultdict(list)
for r in rows:
    g[int(r["max_block"])].append(r)
print("max_block | runs | ms_por_puerta_med | t_med_s | N presentes")
for b in sorted(g):
    rs = g[b]
    print(b, len(rs),
          round(st.median(float(r["time_s"]) / int(r["gates"]) * 1000 for r in rs), 3),
          round(st.median(float(r["time_s"]) for r in rs), 4),
          sorted(set(int(r["n"]) for r in rs)))
