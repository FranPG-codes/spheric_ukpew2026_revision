"""analyze.py — resúmenes (medianas) de los CSV del experimento 1."""
import csv
import os
import statistics as st
from collections import defaultdict

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def med(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) not in ("", None)]
    return st.median(vals) if vals else float("nan")


def group(rows, *keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def show(title, header, lines):
    print("\n" + title)
    print(" | ".join(header))
    for l in lines:
        print(" | ".join(str(x) for x in l))


a = load("exp1a_random.csv")
if a:
    lines = []
    for (n, k), rs in sorted(group(a, "n", "k").items(), key=lambda t: (int(t[0][0]), int(t[0][1]))):
        lines.append([n, k, len(rs), round(med(rs, "time_s"), 4), med(rs, "max_block"),
                      round(med(rs, "mean_block"), 2), med(rs, "entries"),
                      max(int(r["entries"]) for r in rs), med(rs, "largest_comp"),
                      min(float(r["quantized_frac"]) for r in rs),
                      max((float(r["err_doki"]) for r in rs if r["err_doki"]), default="")])
    show("1a aleatorios", ["n", "k", "runs", "t_med", "maxblk_med", "meanblk_med", "entries_med",
                           "entries_max", "largest_med", "quant_min", "err_doki_max"], lines)
    # fracción de ejecuciones con bloque máximo = n
    lines = []
    for (n, k), rs in sorted(group(a, "n", "k").items(), key=lambda t: (int(t[0][0]), int(t[0][1]))):
        lines.append([n, k, sum(1 for r in rs if int(r["largest_comp"]) == int(n)) / len(rs),
                      round(st.mean(int(r["n_cnot"]) for r in rs) / int(n), 2)])
    show("1a fracción con componente final = N", ["n", "k", "frac", "cnot_por_qubit"], lines)

b = load("exp1b_structured.csv")
if b:
    lines = []
    for (fam, n, shape), rs in sorted(group(b, "family", "n", "shape").items(), key=lambda t: (t[0][0], int(t[0][1]))):
        lines.append([fam, n, shape, round(med(rs, "time_s"), 4), med(rs, "max_block"),
                      med(rs, "entries"), med(rs, "ent_amp"), med(rs, "ent_phase"), med(rs, "sector_sign"),
                      med(rs, "largest_comp"), min(float(r["quantized_frac"]) for r in rs),
                      max((float(r["err_doki"]) for r in rs if r["err_doki"]), default="")])
    show("1b estructurados", ["family", "n", "shape", "t_med", "maxblk", "entries", "ent_amp",
                              "ent_phase", "sector_sign", "largest", "quant_min", "err_doki"], lines)

c = load("exp1c_measure.csv")
if c:
    rc = [r for r in c if r["family"] == "aleatorio_con_medida"]
    lines = []
    for (n, p), rs in sorted(group(rc, "n", "p_meas").items(), key=lambda t: (int(t[0][0]), float(t[0][1]))):
        lines.append([n, p, round(med(rs, "time_s"), 4), med(rs, "max_block"), round(med(rs, "mean_block"), 2),
                      med(rs, "entries"), med(rs, "largest_comp"), med(rs, "n_meas"), med(rs, "n_total")])
    show("1c aleatorio con medida", ["n", "p", "t_med", "maxblk", "meanblk", "entries", "largest",
                                     "n_meas", "n_total"], lines)
    rr = [r for r in c if r["family"] == "codigo_repeticion"]
    lines = [[r["d"], r["rounds"], r["measured"], r["n_total"], round(float(r["time_s"]), 4),
              r["max_block"], r["entries"], r["largest_comp"]] for r in rr]
    show("1c código de repetición", ["d", "rounds", "measured", "n_total", "t", "maxblk", "entries",
                                     "largest"], lines)

d = load("exp1d_completion.csv")
if d:
    lines = []
    for (fam, n, k, mode), rs in sorted(group(d, "family", "n", "k", "mode").items(),
                                        key=lambda t: (t[0][0], int(t[0][1]), int(t[0][2]), t[0][3])):
        lines.append([fam, n, k, mode, len(rs), med(rs, "entries"), med(rs, "largest_comp")])
    show("1d completado de sectores imposibles", ["family", "n", "k", "mode", "runs", "entries_med",
                                                  "largest_med"], lines)
