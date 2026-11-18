"""analyze_v8.py — Tablas del experimento 8: tiempo mediano y tamaño por
simulador para cada familia y N.  'inv' = inviable (memoria), 'lim' = supera el
límite de tiempo, 'omit' = la serie ya había fallado en un tamaño menor."""
import csv
import os
import statistics as st
from collections import defaultdict

H = os.path.dirname(os.path.abspath(__file__))
SIMS = ["spheric_B", "spheric_A", "doki", "ddsim", "aer_mps"]
R = list(csv.DictReader(open(os.path.join(H, "results_v8cmp", "exp8_compare.csv"))))


def cell(rs):
    if not rs:
        return "—"
    ok = [r for r in rs if r["status"] == "ok"]
    bad = [r["status"] for r in rs if r["status"] not in ("ok", "fidelidad")]
    if len(ok) * 2 <= len(rs) - 0:
        if not ok:
            s = bad[0] if bad else "—"
            return {"inviable": "inv", "timeout": "lim", "omitido": "omit", "error": "err"}.get(s, s)
    t = st.median(float(r["time_s"]) for r in ok)
    sz = st.median(float(r["size"]) for r in ok)
    tag = f" ({len(rs) - len(ok)}✗)" if len(ok) < len(rs) else ""
    return f"{t:.3g} s / {sz:.3g}{tag}"


g = defaultdict(lambda: defaultdict(list))
fid = defaultdict(list)
for r in R:
    key = (r["family"], r["case"], r["k"], r["t"], r["param"], int(r["n"]))
    if r["status"] == "fidelidad":
        fid[r["sim"]].append(float(r["fidelity_vs_doki"]))
    else:
        g[key][r["sim"]].append(r)
print("familia | caso | k | t | p | N | " + " | ".join(SIMS))
for key in sorted(g, key=lambda k: (k[0], k[1], k[2], k[3], k[4], k[5])):
    print(" | ".join(str(x) for x in key) + " | " + " | ".join(cell(g[key][s]) for s in SIMS))
print("\nfidelidad mínima frente a doki (N ≤ 12):", {s: (min(v), len(v)) for s, v in fid.items()})
