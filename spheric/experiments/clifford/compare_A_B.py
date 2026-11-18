"""compare_A_B.py — Opción A (SPHERIC_SWAP_H=1, results_v8A/) frente a B
(solo CNOT hacia atrás, results_v8B/), mismo código y mismas semillas."""
import csv
import os
import statistics as st
from collections import defaultdict

H = os.path.dirname(os.path.abspath(__file__))
INF = float("inf")


def load(d, f):
    p = os.path.join(H, d, f)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def tm(rs):
    v = [float(r["time_s"]) for r in rs]
    return st.median(v) if v else float("nan")


def em(rs):
    v = [int(r["entries"]) for r in rs if r.get("entries")]
    return st.median(v) if v else float("nan")


def paired(f, key, group, label):
    a = {key(r): r for r in load("results_v8A", f)}
    b = {key(r): r for r in load("results_v8B", f)}
    g = defaultdict(lambda: ([], []))
    for k in a.keys() & b.keys():
        ga, gb = g[group(a[k])]
        ga.append(a[k]); gb.append(b[k])
    print(f"\n{label}: grupo | t B → A | entradas B → A")
    tot = [0.0, 0.0]; worse = better = 0
    for k in sorted(g):
        ra, rb = g[k]
        print(" ", k, "|", round(tm(rb), 3), "→", round(tm(ra), 3), "|", em(rb), "→", em(ra))
        for x, y in zip(rb, ra):
            tb, ta = float(x["time_s"]), float(y["time_s"])
            if ta != INF and tb != INF:
                tot[0] += tb; tot[1] += ta
                worse += ta > 1.2 * tb + 0.01
                better += ta < tb / 1.2 - 0.01
    print(f"  TOTAL {label}: tiempo B {tot[0]:.1f} s → A {tot[1]:.1f} s; casos A >20 % más lento: {worse}, >20 % más rápido: {better}")


paired("exp1a_random.csv", lambda r: (r["n"], r["k"], r["seed"]), lambda r: (int(r["n"]), int(r["k"])), "1a")
paired("exp1b_structured.csv", lambda r: (r["family"], r["n"], r["shape"], r["rep"]), lambda r: (r["family"], int(r["n"])), "1b")
paired("exp1c_measure.csv", lambda r: (r["family"], r["n"], r["p_meas"], r["d"], r["rounds"], r["measured"], r["seed"]),
       lambda r: (r["family"], r["n"], r["p_meas"], r["d"], r["rounds"], r["measured"]), "1c")
paired("exp1d_control.csv", lambda r: (r["n"], r["k"], r["seed"], r["variant"], r["f"]), lambda r: (r["variant"], r["f"], int(r["n"])), "1d")
paired("exp2_scaling.csv", lambda r: (r["family"], r["n"], r["shape"], r["rep"]), lambda r: (r["family"], int(r["n"])), "2b")
print("\n6 escalado: (k, N) | B tiempos | A tiempos")
for d in ("results_v8B", "results_v8A"):
    pass
ga, gb = defaultdict(list), defaultdict(list)
for r in load("results_v8A", "exp6_random_scaling.csv"):
    ga[(int(r["k"]), int(r["n"]))].append(r["time_s"])
for r in load("results_v8B", "exp6_random_scaling.csv"):
    gb[(int(r["k"]), int(r["n"]))].append(r["time_s"])
fm = lambda v: "/".join("inv" if x == "inf" else f"{float(x):.2f}" for x in v)
for k in sorted(ga.keys() | gb.keys()):
    print(" ", k, "|", fm(gb.get(k, [])) or "—", "|", fm(ga.get(k, [])) or "—")
