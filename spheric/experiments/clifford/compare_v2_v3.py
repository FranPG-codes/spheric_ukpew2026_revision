"""compare_v2_v3.py — sin completado (results_v2_lsb/) frente a con completado (results_v3/)."""
import csv
import os
import statistics as st
from collections import defaultdict

H = os.path.dirname(os.path.abspath(__file__))


def load(d, name):
    p = os.path.join(H, d, name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def med(xs):
    xs = list(xs)
    return st.median(xs) if xs else float("nan")


def paired(name, keyf, groupf, label):
    a, b = load("results_v2_lsb", name), load("results_v3", name)
    ma = {keyf(r): r for r in a}
    g = defaultdict(list)
    for r in b:
        if keyf(r) in ma:
            g[groupf(r)].append((ma[keyf(r)], r))
    print(f"\n{label}: grupo | entradas v2→v3 (med) | menos/igual/más % | comp. mayor v2→v3 | bloque máx v2→v3 | t v2→v3 (med)")
    tot = defaultdict(int)
    for k, prs in sorted(g.items()):
        e2 = [int(x["entries"]) for x, _ in prs]; e3 = [int(y["entries"]) for _, y in prs]
        less = sum(1 for x, y in zip(e2, e3) if y < x); more = sum(1 for x, y in zip(e2, e3) if y > x)
        n = len(prs)
        tot["n"] += n; tot["less"] += less; tot["more"] += more
        tot["e2"] += sum(e2); tot["e3"] += sum(e3)
        print(k, "|", med(e2), "→", med(e3), "|", round(100 * less / n), "/", round(100 * (n - less - more) / n),
              "/", round(100 * more / n), "|",
              med(int(x["largest_comp"]) for x, _ in prs), "→", med(int(y["largest_comp"]) for _, y in prs), "|",
              med(int(x["max_block"]) for x, _ in prs), "→", med(int(y["max_block"]) for _, y in prs), "|",
              round(med(float(x["time_s"]) for x, _ in prs), 4), "→", round(med(float(y["time_s"]) for _, y in prs), 4))
    if tot["n"]:
        print(f"TOTAL {label}: {tot['n']} casos, entradas {tot['e2']} → {tot['e3']}, "
              f"menos {round(100 * tot['less'] / tot['n'])} %, más {round(100 * tot['more'] / tot['n'])} %")


paired("exp1a_random.csv", lambda r: (r["n"], r["k"], r["seed"]), lambda r: (int(r["n"]), int(r["k"])), "1a")
paired("exp1b_structured.csv", lambda r: (r["family"], r["n"], r["shape"], r["rep"]),
       lambda r: (r["family"], int(r["n"])), "1b")
paired("exp1c_measure.csv",
       lambda r: (r["family"], r["n"], r["p_meas"], r["d"], r["rounds"], r["measured"], r["seed"]),
       lambda r: (r["family"], r["n"], r["p_meas"], r["d"], r["rounds"], r["measured"]), "1c")
paired("exp1d_control.csv", lambda r: (r["n"], r["k"], r["seed"], r["variant"], r["f"]),
       lambda r: (r["variant"], r["f"]), "1d")
