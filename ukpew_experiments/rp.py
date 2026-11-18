"""Random-pair circuits for the UKPEW paper (option B only: SPHERIC_SWAP_H=0)."""
import os, math, time, resource, json, sys
os.environ["SPHERIC_SWAP_H"] = "0"
import numpy as np
from spheres import qsimov_core as sd, _swap
from spheres._codec import encode, SCALE
from spheres._engine import NormalFormData
assert not _swap.ENABLED_H

X = np.array([[0, 1], [1, 0]], complex)
Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]], complex) / math.sqrt(2)
CTRL = {"CX": X, "CZ": Z, "CH": H}

def U3(t, p, l):
    return np.array([[math.cos(t/2), -np.exp(1j*l)*math.sin(t/2)],
                     [np.exp(1j*p)*math.sin(t/2), np.exp(1j*(p+l))*math.cos(t/2)]])

def components(nf):
    parent = list(range(nf.N + 1))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for dct in (nf.ent_amp, nf.ent_phase, nf.sector_sign):
        for (S, j) in dct:
            for s in S:
                ra, rb = find(s), find(j)
                if ra != rb: parent[ra] = rb
    sz = {}
    for q in range(1, nf.N + 1):
        r = find(q); sz[r] = sz.get(r, 0) + 1
    return max(sz.values()), len(sz)

def graph_cmax(N, pairs):
    parent = list(range(N)); size = [1]*N
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb; size[rb] += size[ra]
    return max(size[find(q)] for q in range(N))

def entries(nf):
    return len(nf.ent_amp) + len(nf.ent_phase) + len(nf.sector_sign)

def make_circuit(N, alpha, ctrl, seed, with_u=True, topology="random"):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.05, math.pi/2 - 0.05, N); phi = rng.uniform(-math.pi, math.pi, N)
    M = int(round(alpha * N)); gates = []; pairs = []
    for _ in range(M):
        if topology == "random":
            a, b = (int(x) for x in rng.choice(N, 2, replace=False))
        else:                       # 1D nearest neighbour
            a = int(rng.integers(0, N - 1)); b = a + 1
            if rng.random() < 0.5: a, b = b, a
        pairs.append((a, b))
        gates.append(("C", ctrl, a, b))
        if with_u:
            for q in (a, b):
                gates.append(("U", tuple(rng.uniform(0, 2*math.pi, 3)), q))
    return theta, phi, gates, pairs

def init_registry(N, theta, phi):
    amp = np.zeros(N, np.int32); ph = np.zeros(N, np.int32)
    for k in range(N):
        q = sd._q(k, N); amp[q-1] = encode(theta[k]); ph[q-1] = encode(phi[k])
    return sd.SphericRegistry(NormalFormData(N=N, amp=amp, phase=ph), 0.0)

PATHS = ["diagonal", "x_controlada", "intercambio", "sufijo", "bloque"]

def apply(reg, g, inverse=False):
    if g[0] == "C":
        return sd.registry_apply(reg, CTRL[g[1]], [g[3]], {g[2]}, set(), -1, False)
    U = U3(*g[1])
    if inverse: U = U.conj().T
    return sd.registry_apply(reg, U, [g[2]], set(), set(), -1, False)

def run(N, alpha, ctrl="CX", seed=0, with_u=True, topology="random", inverse=False,
        tlimit=900.0, rz_probe=0):
    theta, phi, gates, pairs = make_circuit(N, alpha, ctrl, seed, with_u, topology)
    reg = init_registry(N, theta, phi); nf0 = reg.nf.copy()
    sd.reset_stats()
    tpath = dict.fromkeys(PATHS, 0.0); npath = dict.fromkeys(PATHS, 0)
    status = "ok"; t_all = 0.0; max_e = 0; done = 0
    seq = list(gates) + ([(g, True) for g in reversed(gates)] if inverse else [])
    for item in seq:
        g, inv = (item if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], bool) else (item, False))
        before = {k: sd.STATS[k] for k in PATHS}
        t0 = time.perf_counter()
        try:
            reg = apply(reg, g, inv)
        except MemoryError as e:
            status = "infeasible:" + ("block" if "bloque" in str(e) else "entries"); break
        dt = time.perf_counter() - t0; t_all += dt; done += 1
        for k in PATHS:
            if sd.STATS[k] != before[k]:
                tpath[k] += dt; npath[k] += 1; break
        if done % 200 == 0:
            max_e = max(max_e, entries(reg.nf))
        if t_all > tlimit:
            status = "timeout"; break
    nf = reg.nf
    cm, nc = components(nf)
    out = dict(N=N, alpha=alpha, ctrl=ctrl, seed=seed, topology=topology, with_u=with_u,
               M=len(pairs), gates=len(gates), applied=done, status=status, time_s=t_all,
               entries=entries(nf), max_entries=max(max_e, entries(nf)), cmax_nf=cm, ncomp_nf=nc,
               cmax_graph=graph_cmax(N, pairs), bloque_max=sd.STATS["bloque_max"],
               **{"t_" + k: tpath[k] for k in PATHS}, **{"n_" + k: npath[k] for k in PATHS})
    if inverse and status == "ok":
        da = np.abs(((nf.amp.astype(np.int64) - nf0.amp + SCALE) % (2*SCALE)) - SCALE).max()
        dp = np.abs(((nf.phase.astype(np.int64) - nf0.phase + SCALE) % (2*SCALE)) - SCALE).max()
        out.update(inv_entries=entries(nf), inv_max_amp_err_rad=float(da)*math.pi/SCALE,
                   inv_max_phase_err_rad=float(dp)*math.pi/SCALE)
    if rz_probe and status == "ok":
        rng = np.random.default_rng(seed + 999); t0 = time.perf_counter()
        for _ in range(rz_probe):
            q = int(rng.integers(0, N))
            reg = sd.registry_apply(reg, np.diag([1, np.exp(1j*rng.uniform(0, 6.28))]), [q], set(), set(), -1, False)
        out["t_rz_probe_per_gate"] = (time.perf_counter() - t0) / rz_probe
    out["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out

if __name__ == "__main__":
    print(json.dumps(run(**json.loads(sys.argv[1]))))
