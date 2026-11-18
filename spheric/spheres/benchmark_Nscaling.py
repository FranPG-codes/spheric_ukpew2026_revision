"""
Benchmark QSimov: escalado en N con M=100 CNOTs fijos (seed=42).

Para cada N se miden:
  · Tiempo de inicialización Ry(π/2)×N
  · Tiempo total de los 100 CNOTs
  · Número de esferas activas al final
  · Tamaño máximo de bloque entrelazado encontrado
  · ms por CNOT

Qiskit no puede ejecutar ninguno de estos casos (2^N amplitudes).
"""
import sys, os, time, random, math
import numpy as np
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import spheres

M    = 100    # CNOTs fijos
SEED = 42

Ns_to_run = [200, 300, 500, 1000, 2000, 5000, 10_000, 50_000, 100_000]

# ── Precomputar bloque máximo con union-find (gratis) ─────────────────────────
def max_block(N, pairs):
    parent = list(range(N+1)); rank = [0]*(N+1)
    def find(x):
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b):
        ra,rb=find(a),find(b)
        if ra==rb: return
        if rank[ra]<rank[rb]: ra,rb=rb,ra
        parent[rb]=ra
        if rank[ra]==rank[rb]: rank[ra]+=1
    for c,t in pairs: union(c,t)
    roots=Counter(find(q) for q in range(1,N+1))
    return max(roots.values())

def make_pairs(N):
    rng=random.Random(SEED)
    pairs=[]
    for _ in range(M):
        c=rng.randint(1,N); t=rng.randint(1,N)
        while t==c: t=rng.randint(1,N)
        pairs.append((c,t))
    return pairs

# ── Cabecera ──────────────────────────────────────────────────────────────────
print(f"\n{'='*80}")
print(f"  QSimov  M={M} CNOTs fijos  |  umbral percolación N_c = {2*M}")
print(f"  Qiskit necesitaría 2^N amplitudes — imposible para cualquier N de esta tabla")
print(f"{'='*80}\n")

print(f"{'N':>8}  {'grado':>6}  {'blq_max':>8}  {'t_init(ms)':>11}  {'t_cnots(ms)':>12}"
      f"  {'esferas':>8}  {'ms/CNOT':>9}")
print("-"*74)

for N in Ns_to_run:
    pairs = make_pairs(N)
    blq   = max_block(N, pairs)
    grado = 2*M/N

    # Inicialización
    nf = spheres.NormalForm.zero(N)
    t0 = time.perf_counter()
    for q in range(1, N+1):
        nf = nf.apply_ry(q, math.pi/2)
    t_init = (time.perf_counter()-t0)*1e3

    # 100 CNOTs
    t0 = time.perf_counter()
    for c,t in pairs:
        nf = nf.apply_ry(t, math.pi, controls={c: 1})
    t_cnots = (time.perf_counter()-t0)*1e3

    sp = len(nf.active_params())
    ms_per = t_cnots / M

    print(f"{N:>8}  {grado:>6.3f}  {blq:>8}  {t_init:>11.1f}  {t_cnots:>12.1f}"
          f"  {sp:>8}  {ms_per:>9.3f}")

print()
print("  Nota: 'esferas' << 2^N en todos los casos — representación exponencialmente compacta.")
