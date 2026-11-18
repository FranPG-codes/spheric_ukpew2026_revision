"""compare_v1_v2.py — núcleo 0.2.0 (results/) frente a núcleo nativo 0.3.0 (results_v2_lsb/)."""
import csv
import os
import statistics as st
from collections import defaultdict

H = os.path.dirname(os.path.abspath(__file__))


def load(d, name):
    p = os.path.join(H, d, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def med(rs, k):
    v = [float(r[k]) for r in rs if r.get(k) not in ("", None)]
    return st.median(v) if v else float("nan")


v1, v2 = load("results", "exp1a_random.csv"), load("results_v2_lsb", "exp1a_random.csv")
key = lambda r: (int(r["n"]), int(r["k"]), int(r["seed"]))
m1 = {key(r): r for r in v1}
g = defaultdict(list)
for r in v2:
    g[(int(r["n"]), int(r["k"]))].append(r)
print("1a  n k | t_v1 | t_v2 | speedup_pareado_med | %nativas | bloque_construido_max_med | bloque(componente)_med | entradas v1/v2")
for (n, k), rs in sorted(g.items()):
    sp = [float(m1[key(r)]["time_s"]) / float(r["time_s"]) for r in rs]
    nat = [(int(r["path_diagonal"]) + int(r["path_x"])) / int(r["gates"]) for r in rs]
    print(n, k, "|", round(med([m1[key(r)] for r in rs], "time_s"), 4), "|", round(med(rs, "time_s"), 4), "|",
          round(st.median(sp), 2), "|", round(100 * st.median(nat)), "|", med(rs, "built_block_max"), "|",
          med(rs, "max_block"), "|", med([m1[key(r)] for r in rs], "entries"), "/", med(rs, "entries"))

# tiempo por puerta de bloque frente al bloque construido (v2)
print("\n1a v2: ms por puerta frente a bloque construido máx")
gb = defaultdict(list)
for r in v2:
    gb[int(r["built_block_max"])].append(float(r["time_s"]) / int(r["gates"]) * 1000)
for b in sorted(gb):
    print(b, len(gb[b]), round(st.median(gb[b]), 3))

b1, b2 = load("results", "exp1b_structured.csv"), load("results_v2_lsb", "exp1b_structured.csv")
bm = load("results_v2_msb", "exp1b_structured.csv")
print("\n1b familia n | t_v1 | t_v2_lsb | t_v2_msb | bloque construido lsb/msb")
gg = defaultdict(list)
for r in b1:
    gg[(r["family"], int(r["n"]))].append(("v1", r))
for r in b2:
    gg[(r["family"], int(r["n"]))].append(("lsb", r))
for r in bm:
    gg[(r["family"], int(r["n"]))].append(("msb", r))
for (fam, n), items in sorted(gg.items()):
    d = defaultdict(list)
    for tag, r in items:
        d[tag].append(r)
    print(fam, n, "|", *[round(med(d[t], "time_s"), 4) if d[t] else "-" for t in ("v1", "lsb", "msb")], "|",
          med(d["lsb"], "built_block_max") if d["lsb"] else "-", "/", med(d["msb"], "built_block_max") if d["msb"] else "-")

c1, c2 = load("results", "exp1c_measure.csv"), load("results_v2_lsb", "exp1c_measure.csv")
print("\n1c  familia n p d rondas medido | t_v1 | t_v2")
k1 = lambda r: (r["family"], r["n"], r["p_meas"], r["d"], r["rounds"], r["measured"], r["seed"])
mc = {k1(r): r for r in c1}
gc = defaultdict(list)
for r in c2:
    gc[(r["family"], r["n"], r["p_meas"], r["d"], r["rounds"], r["measured"])].append(r)
for kk, rs in sorted(gc.items()):
    print(*kk, "|", round(med([mc[k1(r)] for r in rs if k1(r) in mc], "time_s"), 4), "|", round(med(rs, "time_s"), 4),
          "| nat%", round(100 * st.median((int(r["path_diagonal"]) + int(r["path_x"])) / max(1, int(r["gates"])) for r in rs)))

d1, d2 = load("results", "exp1d_control.csv"), load("results_v2_lsb", "exp1d_control.csv")
if d2:
    print("\n1d variante (n=12,k=8) | t_v1 | t_v2 | %nativas")
    for v, f in (("clifford", "0.0"), ("T", "0.25"), ("T", "1.0"), ("generico", "1.0")):
        a = [r for r in d1 if r["n"] == "12" and r["k"] == "8" and r["variant"] == v and r["f"] == f]
        b = [r for r in d2 if r["n"] == "12" and r["k"] == "8" and r["variant"] == v and r["f"] == f]
        print(v, f, "|", round(med(a, "time_s"), 3), "|", round(med(b, "time_s"), 3), "|",
              round(100 * st.median((int(r["path_diagonal"]) + int(r["path_x"])) / int(r["gates"]) for r in b)))
