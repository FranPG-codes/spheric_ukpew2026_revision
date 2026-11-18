"""control_v3.py — 1.d con y sin completado, N = 12, k = 8 (y razón genérico/Clifford pareada)."""
import csv
import os
import statistics as st

H = os.path.dirname(os.path.abspath(__file__))
for d in ("results_v2_lsb", "results_v3"):
    rows = [r for r in csv.DictReader(open(os.path.join(H, d, "exp1d_control.csv")))
            if r["n"] == "12" and r["k"] == "8"]
    by = {}
    for r in rows:
        by.setdefault((r["variant"], r["f"]), {})[r["seed"]] = r
    cl = by[("clifford", "0.0")]
    print(d)
    for key, rs in sorted(by.items()):
        ratio = st.median((int(r["entries"]) + 1) / (int(cl[s]["entries"]) + 1) for s, r in rs.items())
        print(" ", key, "entradas_med", st.median(int(r["entries"]) for r in rs.values()),
              "t_med", round(st.median(float(r["time_s"]) for r in rs.values()), 3),
              "razón_pareada_vs_clifford", round(ratio, 2))
