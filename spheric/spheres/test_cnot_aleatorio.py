"""
test_cnot_aleatorio.py — Secuencias de CNOT aleatorias, hacia delante y hacia
atrás, frente a QSimov con vector de estado (doki).

Para cada semilla:
  1. Registro de N = 20 qubits; cada qubit se inicializa al azar en amplitud y
     fase: |q⟩ = cos θ |0⟩ + e^{iφ} sin θ |1⟩, θ ∈ (0, π/2), φ ∈ (−π, π].
     doki recibe el producto tensorial (2^20 amplitudes); Spheric recibe las 20
     esferas directamente (forma normal sin entrelazamiento).
  2. Se aplican 20 CNOT entre pares de qubits al azar, alternando hacia
     delante (control antes que el target en el orden de la forma normal) y
     hacia atrás.  Las mismas puertas en doki, en Spheric con la opción B
     (por defecto) y en Spheric con la opción A (SPHERIC_SWAP_H=1).
  3. Comprobaciones:
     a) las formas normales de A y B son idénticas (mismos enteros, mismas
        entradas, misma fase global);
     b) el vector de doki convertido a esferas (extractor de Spheric) coincide
        con la forma normal de Spheric, coeficiente a coeficiente, salvo la
        resolución de la codificación;
     c) la forma normal de Spheric convertida a vector de estado coincide con
        el vector de doki, amplitud a amplitud (incluida la fase global).

Ejecutar:  python -m spheres.test_cnot_aleatorio [semillas] [N] [puertas]
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np

import doki
from spheres import qsimov_core as sdoki, _swap
from spheres._codec import encode, SCALE
from spheres._engine import NormalFormData

X = np.array([[0, 1], [1, 0]], dtype=complex)
TOL_ENC = 64            # unidades de la codificación (64·π/2^31 ≈ 9·10⁻⁸ rad)
TOL_AMP = 1e-6
TOL_RAD = 1e-6          # fase global
TOL_RAD_MAX = 1e-5      # θ y φ en cualquier sector, por improbable que sea
TOL_W = TOL_AMP         # θ ponderado por la amplitud del sector, |Δθ|·√P(S): misma tolerancia que las amplitudes


def random_spheres(n, rng):
    theta = rng.uniform(0.05, math.pi / 2 - 0.05, n)       # amplitudes no nulas
    phi = rng.uniform(-math.pi, math.pi, n)
    return theta, phi


def product_vector(theta, phi):
    """Producto tensorial en el orden de doki (id k = bit k del índice)."""
    v = np.array([1.0 + 0j])
    for k in reversed(range(len(theta))):                  # bit más alto primero
        q = np.array([math.cos(theta[k]), np.exp(1j * phi[k]) * math.sin(theta[k])])
        v = np.kron(v, q)
    return v


def spheric_from_spheres(theta, phi):
    n = len(theta)
    amp = np.zeros(n, dtype=np.int32)
    ph = np.zeros(n, dtype=np.int32)
    for k in range(n):
        q = sdoki._q(k, n)                                  # id de QSimov → posición
        amp[q - 1] = encode(theta[k])
        ph[q - 1] = encode(phi[k])
    return sdoki.SphericRegistry(NormalFormData(N=n, amp=amp, phase=ph), 0.0)


def cnot_sequence(n, n_gates, rng):
    """Pares al azar; las puertas pares hacia delante y las impares hacia atrás
    (según la posición en la forma normal)."""
    ops = []
    for g in range(n_gates):
        a, b = (int(x) for x in rng.choice(n, 2, replace=False))
        first, last = sorted((a, b), key=lambda k: sdoki._q(k, n))
        ops.append((first, last) if g % 2 == 0 else (last, first))   # (control, target)
    return ops


def nf_identical(a, b):
    return (np.array_equal(a.nf.amp, b.nf.amp) and np.array_equal(a.nf.phase, b.nf.phase)
            and a.nf.ent_amp == b.nf.ent_amp and a.nf.ent_phase == b.nf.ent_phase
            and a.nf.sector_sign == b.nf.sector_sign and a.gphase == b.gphase)


def _w(v):
    return ((int(v) + SCALE) % (2 * SCALE)) - SCALE


def nf_distance(a, b):
    """Mayor diferencia (unidades de codificación) entre coeficientes de las dos
    formas normales, y fase global (rad).  Entradas ausentes = 0."""
    d = 0
    for f in ("amp", "phase"):
        d = max(d, max(abs(_w(int(x) - int(y))) for x, y in zip(getattr(a.nf, f), getattr(b.nf, f))))
    for f in ("ent_amp", "ent_phase"):
        A, B = getattr(a.nf, f), getattr(b.nf, f)
        for k in A.keys() | B.keys():
            d = max(d, abs(_w(int(A.get(k, 0)) - int(B.get(k, 0)))))
    signs_equal = set(a.nf.sector_sign) == set(b.nf.sector_sign)
    dg = abs(math.remainder(a.gphase - b.gphase, 2 * math.pi))
    return d, signs_equal, dg


def sphere_distance(a, b, v=None):
    """Compara las esferas qubit a qubit y sector a sector: θᵢ(S), φᵢ(S) y σᵢ(S)
    evaluados en todas las asignaciones de los qubits de los que dependen
    (en cualquiera de las dos formas normales).  Devuelve las mayores
    diferencias de θ y de φ (rad; φ solo donde sin θ > 10⁻⁶) y si σ coincide."""
    from spheres._simplify import _Index, _eval
    ia, ib = _Index(a.nf), _Index(b.nf)
    dth = dph = dthw = dphw = 0.0
    sig_ok = True
    n = a.nf.N
    p = None
    if v is not None:                       # probabilidades, eje k = posición k+1 de la forma normal
        p = np.abs(v) ** 2
        p = p.reshape([2] * n)              # eje 0 = bit más alto del índice de doki
        ax_of = {sdoki._q(n - 1 - ax, n): ax for ax in range(n)}
    for i in range(1, a.nf.N + 1):
        V = set()
        for ix in (ia, ib):
            for f in ("amp", "phase", "sign"):
                V |= ix.support(f, i)
        vs = sorted(V)
        m = len(vs)
        pos = {v: 1 << (m - 1 - k) for k, v in enumerate(vs)}
        tha = _eval(ia.amp[i], pos, m) * (math.pi / SCALE)
        thb = _eval(ib.amp[i], pos, m) * (math.pi / SCALE)
        pha = _eval(ia.phase[i], pos, m) * (math.pi / SCALE)
        phb = _eval(ib.phase[i], pos, m) * (math.pi / SCALE)
        sga = _eval(ia.sign[i], pos, m, xor=True)
        sgb = _eval(ib.sign[i], pos, m, xor=True)
        w = lambda x: np.abs(np.remainder(x + math.pi, 2 * math.pi) - math.pi)
        dth = max(dth, float(np.max(w(tha - thb))))
        if p is not None:
            # P(S) de cada asignación de V: marginal de doki sobre esos qubits
            keep = [ax_of[q] for q in vs]
            other = tuple(ax for ax in range(n) if ax not in keep)
            marg = p.sum(axis=other) if other else p
            order = np.argsort(keep)                          # ejes de marg en orden creciente
            marg = np.transpose(marg, np.argsort(order)) if m else marg
            pv = np.asarray(marg).reshape(-1) if m else np.array([1.0])
            dthw = max(dthw, float(np.max(w(tha - thb) * np.sqrt(pv))))
            # φ pesa lo que la rama |1⟩ del sector: |Δφ|·sin θ·√P(S)
            dphw = max(dphw, float(np.max(w(pha - phb) * np.abs(np.sin(tha)) * np.sqrt(pv))))
        mask = np.abs(np.sin(tha)) > 1e-6
        if mask.any():
            dph = max(dph, float(np.max(w(pha - phb)[mask])))
        mask0 = np.abs(np.cos(tha)) > 1e-6
        sig_ok &= bool(np.array_equal(sga[mask0], sgb[mask0]))
    return dth, dph, sig_ok, dthw, dphw


# ─── Tolerancia en unidades de la codificación ───────────────────────────────
# Unidad u = π/2^31 (diferencia entre dos ángulos codificados consecutivos).
# Cada puerta vuelve a codificar los valores que toca (½ u) y el error se
# propaga, así que tras G puertas se admite TOL_U_POR_PUERTA·G unidades en θ.
# φ se mide respecto a la amplitud de la rama |0⟩: un error de amplitud de
# ~1 u se convierte en ~1/|cos θ| unidades de fase, y por el reparto de la
# fase común afecta también a los qubits anteriores.  Por eso en φ se admite
# la misma tolerancia multiplicada por κ = 1/min|cos θ| del estado (sobre
# los sectores con cos θ ≠ 0; donde cos θ = 0 la fase se fija por convención).
TOL_U_POR_PUERTA = 2
UNIT = math.pi / SCALE


def spheres_match(a, b, n_gates, ref=None):
    """Compara dos formas normales esfera a esfera, sector a sector, en
    unidades u.  `ref` (la forma normal de referencia, por defecto a) da κ.
    Devuelve un dict con las diferencias, las tolerancias y ok."""
    from spheres._simplify import _Index, _eval
    ref = a if ref is None else ref
    ia, ib, ir = _Index(a.nf), _Index(b.nf), _Index(ref.nf)
    n = a.nf.N
    dth = dph = 0
    cmin = 1.0
    sig_ok = True
    for i in range(1, n + 1):
        V = set()
        for ix in (ia, ib, ir):
            for f in ("amp", "phase", "sign"):
                V |= ix.support(f, i)
        vs = sorted(V)
        m = len(vs)
        pos = {v: 1 << (m - 1 - k) for k, v in enumerate(vs)}
        ta, tb, tr = (_eval(ix.amp[i], pos, m) for ix in (ia, ib, ir))
        wrap = lambda x: np.abs(((x + SCALE) % (2 * SCALE)) - SCALE)   # noqa: E731
        dth = max(dth, int(np.max(wrap(ta - tb))))
        c = np.abs(np.cos(tr * UNIT))
        nz = c > 1e-6
        if nz.any():
            cmin = min(cmin, float(np.min(c[nz])))
        s1 = np.abs(np.sin(tr * UNIT)) > 1e-6
        if s1.any():
            d = wrap(_eval(ia.phase[i], pos, m) - _eval(ib.phase[i], pos, m))
            dph = max(dph, int(np.max(d[s1])))
        c0 = np.abs(np.cos(tr * UNIT)) > 1e-6
        sig_ok &= bool(np.array_equal(_eval(ia.sign[i], pos, m, xor=True)[c0],
                                      _eval(ib.sign[i], pos, m, xor=True)[c0]))
    kappa = 1.0 / cmin
    tol_th = TOL_U_POR_PUERTA * n_gates
    tol_ph = tol_th * kappa
    dg = abs(math.remainder(a.gphase - b.gphase, 2 * math.pi)) / UNIT
    ok = dth <= tol_th and dph <= tol_ph and sig_ok and dg <= tol_ph
    return dict(dth=dth, dph=dph, kappa=kappa, tol_th=tol_th, tol_ph=tol_ph, dg=dg, sig=sig_ok, ok=ok)


def fmt_match(r):
    return (f"Δθ {r['dth']} u (≤ {r['tol_th']}), Δφ {r['dph']} u (≤ {r['tol_ph']:.0f}, κ = {r['kappa']:.0f}), "
            f"σ {'=' if r['sig'] else '≠'}, fase global {r['dg']:.0f} u → {'OK' if r['ok'] else 'FALLO'}")


def run(seed, n=20, n_gates=20, verbose=True):
    rng = np.random.default_rng(seed)
    theta, phi = random_spheres(n, rng)
    ops = cnot_sequence(n, n_gates, rng)

    t0 = time.perf_counter()
    rd = doki.registry_new_data(n, list(product_vector(theta, phi)), False)
    gx = doki.gate_new(1, X.tolist(), False)
    for c, t in ops:
        rd = doki.registry_apply(rd, gx, [t], {c}, set(), -1, False)
    v_doki = np.array([doki.registry_get(rd, i, False, False) for i in range(1 << n)])
    t_doki = time.perf_counter() - t0

    out = {}
    for name, h in (("B", False), ("A", True)):
        _swap.ENABLED_H = h
        sdoki.reset_stats()
        t0 = time.perf_counter()
        r = spheric_from_spheres(theta, phi)
        for c, t in ops:
            r = sdoki.registry_apply(r, X, [t], {c}, set(), -1, False)
        out[name] = (r, time.perf_counter() - t0, dict(sdoki.STATS))
    _swap.ENABLED_H = False
    rA, rB = out["A"][0], out["B"][0]

    # a) A y B idénticas
    ok_ab = nf_identical(rA, rB)
    # b) vector de doki → esferas, frente a Spheric (esfera a esfera, sector a sector)
    t0 = time.perf_counter()
    r_ext = sdoki.registry_new_data(n, v_doki)
    t_ext = time.perf_counter() - t0
    mt = spheres_match(r_ext, rB, n_gates)
    ok_ext = mt["ok"]
    # c) Spheric → vector, frente a doki
    v_sph = rB.statevector()
    err_v = float(np.max(np.abs(v_sph - v_doki)))
    ok_v = err_v < TOL_AMP

    n_ent = len(rB.nf.ent_amp) + len(rB.nf.ent_phase) + len(rB.nf.sector_sign)
    st = out["B"][2]
    if verbose:
        print(f"semilla {seed}: A=B {'sí' if ok_ab else 'NO'} | doki→esferas vs Spheric: {fmt_match(mt)} | "
              f"Spheric→vector vs doki: error máx {err_v:.1e} → {'OK' if ok_v else 'FALLO'} | "
              f"entradas {n_ent} | caminos B: x_controlada {st['x_controlada']}, intercambio "
              f"{st['intercambio']} ({st['swaps']} intercambios), bloque {st['bloque']} | "
              f"t doki {t_doki:.2f} s, Spheric B {out['B'][1]:.3f} s, A {out['A'][1]:.3f} s, "
              f"extracción {t_ext:.1f} s", flush=True)
    return ok_ab and ok_ext and ok_v


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    g = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    print(f"N = {n}, {g} CNOT alternando delante/atrás, {seeds} semillas, orden {sdoki.QUBIT_ORDER}")
    res = [run(s, n, g) for s in range(seeds)]
    print(f"TOTAL: {sum(res)}/{len(res)} semillas correctas")
    return all(res)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
