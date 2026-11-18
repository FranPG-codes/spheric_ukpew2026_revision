"""
Benchmark QSimov — N=100 qubits
·  Superposición uniforme: Ry(π/2) en cada qubit
·  100 CNOTs aleatorios en 10 lotes de 10 (seed=42)
·  QSimov únicamente (Qiskit no puede con 2^100 amplitudes)

Se aborta cuando el bloque entrelazado supera BLOCK_LIMIT qubits,
ya que O(N·2^N) con N>25 supera la RAM y el tiempo disponibles.

Métricas por CNOT y por lote:
  - Tiempo (ms)
  - Número de esferas activas
  - Tamaño del bloque entrelazado involucrado
"""
import sys, os, time, random, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import spheres

# ─── Parámetros ───────────────────────────────────────────────────────────────
N          = 100
SEED       = 42
BATCHES    = 10
BATCH_SIZE = 10
BLOCK_LIMIT = 25   # bloque máximo práctico: 2^25 = 32M amplitudes

# ─── CNOTs aleatorios ─────────────────────────────────────────────────────────
rng   = random.Random(SEED)
pairs = []
for _ in range(BATCHES * BATCH_SIZE):
    c = rng.randint(1, N)
    t = rng.randint(1, N)
    while t == c: t = rng.randint(1, N)
    pairs.append((c, t))

# ─── Union-Find para anticipar tamaños de bloque ──────────────────────────────
parent = list(range(N + 1))
rank   = [0] * (N + 1)

def uf_find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def uf_size(x):
    root = uf_find(x)
    return sum(1 for q in range(1, N + 1) if uf_find(q) == root)

def uf_union(a, b):
    ra, rb = uf_find(a), uf_find(b)
    if ra == rb: return
    if rank[ra] < rank[rb]: ra, rb = rb, ra
    parent[rb] = ra
    if rank[ra] == rank[rb]: rank[ra] += 1

# ─── Inicialización QSimov ────────────────────────────────────────────────────
print(f"\n{'='*72}")
print(f"  QSimov  N={N} qubits   (Qiskit requeriría 2^{N} amplitudes ≈ 10^{int(N*math.log10(2))} floats)")
print(f"{'='*72}")

nf = spheres.NormalForm.zero(N)
t0 = time.perf_counter()
for q in range(1, N + 1):
    nf = nf.apply_ry(q, math.pi / 2)
t_init = (time.perf_counter() - t0) * 1e3
sp_init = len(nf.active_params())
print(f"\n  Init Ry(π/2)×{N}: {t_init:.1f} ms  |  esferas: {sp_init}")
print()

# ─── Cabecera tabla ───────────────────────────────────────────────────────────
print(f"{'CNOT':>5} {'Lote':>4} {'Par':>10}  {'Blq':>4} {'ms/op':>8} "
      f"{'Esferas':>9}  {'Nota'}")
print("-" * 72)

# ─── Bucle principal ──────────────────────────────────────────────────────────
batch_times   = []   # (t_ms, n_esferas, blq_max, n_cnots_ok)
aborted_at    = None

t_batch = 0.0
blq_max_batch = 0
n_ok_batch    = 0

for idx, (c, t) in enumerate(pairs):
    lote = idx // BATCH_SIZE + 1

    # Tamaño anticipado del bloque (union-find, antes de aplicar)
    blq_c = uf_size(c)
    blq_t = uf_size(t)
    blq_after = blq_c + blq_t if uf_find(c) != uf_find(t) else blq_c

    if blq_after > BLOCK_LIMIT:
        # Guardar lote en curso y abortar
        sp_now = len(nf.active_params())
        print(f"{idx+1:>5} {lote:>4} ({c:>3},{t:>3})  {blq_after:>4}   —    "
              f"{sp_now:>9}  ← BLOQUE {blq_after}>{BLOCK_LIMIT} qubits: ABORT")
        aborted_at = idx + 1
        break

    # Aplicar CNOT
    t0 = time.perf_counter()
    nf = nf.apply_ry(t, math.pi, controls={c: 1})
    dt = (time.perf_counter() - t0) * 1e3
    uf_union(c, t)

    sp = len(nf.active_params())
    blq_max_batch = max(blq_max_batch, blq_after)
    t_batch  += dt
    n_ok_batch += 1

    nota = ""
    print(f"{idx+1:>5} {lote:>4} ({c:>3},{t:>3})  {blq_after:>4} {dt:>8.2f} "
          f"{sp:>9}  {nota}")

    # Al final de cada lote (o cuando forzamos cierre)
    if (idx + 1) % BATCH_SIZE == 0:
        batch_times.append((t_batch, sp, blq_max_batch, n_ok_batch))
        t_batch = 0.0; blq_max_batch = 0; n_ok_batch = 0

# Si el lote en curso no se cerró por abort
if aborted_at is not None and n_ok_batch > 0:
    sp_now = len(nf.active_params())
    batch_times.append((t_batch, sp_now, blq_max_batch, n_ok_batch))

# ─── Resumen por lote ─────────────────────────────────────────────────────────
print()
print(f"{'='*72}")
print(f"  RESUMEN POR LOTE")
print(f"{'='*72}")
print(f"{'Lote':>4} {'CNOTs':>6} {'t_lote(ms)':>12} {'Esferas':>9} "
      f"{'Blq_max':>8}  {'ms/CNOT':>9}")
print("-" * 58)
for b, (dt, sp, blq, nok) in enumerate(batch_times):
    ms_per = dt / nok if nok > 0 else 0
    lote_idx = (b + 1) * BATCH_SIZE
    marker = " ←parcial" if nok < BATCH_SIZE else ""
    print(f"{b+1:>4} {lote_idx:>6} {dt:>12.1f} {sp:>9} {blq:>8}  {ms_per:>9.2f}{marker}")
print()

# ─── Diagnóstico ──────────────────────────────────────────────────────────────
sp_final = len(nf.active_params())
print(f"  Esferas finales : {sp_final:,}")
print(f"  Parámetros max  : 2^{N}-1 ≈ 10^{int(N*math.log10(2))} (inaccesible)")
print(f"  Fracción usada  : {sp_final} / 2^{N}  ≈  {sp_final} / 10^{int(N*math.log10(2))}")
print()
if aborted_at:
    print(f"  ⚠  Abortado en CNOT {aborted_at}: bloque > {BLOCK_LIMIT} qubits.")
    print(f"     Para continuar se necesitaría O(N·2^N) con N>{BLOCK_LIMIT},")
    print(f"     equivalente a procesar >2^{BLOCK_LIMIT:d} = {2**BLOCK_LIMIT:,} amplitudes por CNOT.")
    print(f"     → Punto de parada inherente al algoritmo de statevec exacto.")
