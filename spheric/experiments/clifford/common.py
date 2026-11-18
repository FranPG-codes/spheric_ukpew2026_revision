"""
common.py — utilidades comunes de los experimentos Clifford.

· Construcción de circuitos como listas de operaciones QSimov:
      ("H", t) · ("S", t) · ("CX", c, t) · ("CZ", a, b) · ("M", t)
  (ids de QSimov: 0 = bit menos significativo).
· Ejecución sobre el núcleo Spheric (QRegistry o QSystem con doki=sdoki):
      - una pasada sin instrumentar → tiempo de reloj de pared;
      - una pasada instrumentada con la MISMA semilla → bloque máximo |Q|,
        tamaño de la forma normal, cuantización de los ángulos.
· Validación opcional frente a doki (núcleo original de QSimov).
"""

from __future__ import annotations

import math
import time

import numpy as np
import qsimov as qj
from spheres import qsimov_core as sdoki
from spheres._codec import SCALE
import os as _os

# SPHERIC_NATIVE=0 desactiva los caminos nativos (núcleo 0.2.0)
sdoki.NATIVE = _os.environ.get("SPHERIC_NATIVE", "1") == "1"

S_GATE = f"P({math.pi / 2!r})"          # S = diag(1, i); QSimov no tiene alias "S"
_ORIG_APPLY = sdoki.registry_apply
_ORIG_MEASURE = sdoki.registry_measure

# ─── Instrumentación ─────────────────────────────────────────────────────────

class Stats:
    def __init__(self):
        self.max_block = 0
        self.block_sum = 0
        self.gates = 0
        self.max_entries = 0

    def as_dict(self):
        return {"max_block": self.max_block,
                "mean_block": self.block_sum / self.gates if self.gates else 0.0,
                "gates": self.gates,
                "max_entries": self.max_entries}


STATS: Stats | None = None


def nf_entries(nf) -> int:
    return len(nf.ent_amp) + len(nf.ent_phase) + len(nf.sector_sign)


def _apply_instrumented(reg, gate, targets, controls, anticontrols,
                        num_threads=-1, verbose=False):
    nf = reg.nf
    N = nf.N
    inv = [N - p for p in list(targets) + list(controls or ()) + list(anticontrols or ())]
    q = len(sdoki._component(nf, inv))
    out = _ORIG_APPLY(reg, gate, targets, controls, anticontrols, num_threads, verbose)
    if STATS is not None:
        STATS.gates += 1
        STATS.block_sum += q
        STATS.max_block = max(STATS.max_block, q)
        STATS.max_entries = max(STATS.max_entries, nf_entries(out.nf))
    return out


def instrument(on: bool):
    sdoki.registry_apply = _apply_instrumented if on else _ORIG_APPLY


# ─── Métricas de la forma normal ─────────────────────────────────────────────

QUARTER = SCALE // 4          # encode(π/4) = 2^29


def nf_metrics(nf) -> dict:
    """Tamaño, componentes y cuantización (múltiplos de π/4) de una forma normal."""
    vals = [int(v) for v in nf.amp] + [int(v) for v in nf.phase] \
        + [int(v) for v in nf.ent_amp.values()] + [int(v) for v in nf.ent_phase.values()]
    tol = 64                                   # unidades int32 (≈ 1e-7 rad)
    quant = sum(1 for v in vals if min(v % QUARTER, QUARTER - v % QUARTER) <= tol)
    comps = sdoki._component  # noqa
    # tamaños de componentes
    seen, sizes = set(), []
    for q in range(1, nf.N + 1):
        if q in seen:
            continue
        c = sdoki._component(nf, [q])
        seen.update(c)
        sizes.append(len(c))
    return {"entries": nf_entries(nf),
            "ent_amp": len(nf.ent_amp), "ent_phase": len(nf.ent_phase),
            "sector_sign": len(nf.sector_sign),
            "largest_comp": max(sizes) if sizes else 0,
            "n_comps": len(sizes),
            "quantized_frac": quant / len(vals) if vals else 1.0}


# ─── Circuitos ───────────────────────────────────────────────────────────────

def random_clifford(n: int, n_gates: int, rng, p_cnot: float = 0.5) -> list:
    """Puertas al azar: CNOT con prob. p_cnot sobre un par al azar; si no, H o S."""
    ops = []
    for _ in range(n_gates):
        if n > 1 and rng.random() < p_cnot:
            c, t = (int(x) for x in rng.choice(n, 2, replace=False))
            ops.append(("CX", c, t))
        else:
            ops.append(("H" if rng.random() < 0.5 else "S", int(rng.integers(n))))
    return ops


def apply_ops(struct, ops, rng=None):
    """Aplica la lista de operaciones a un QRegistry/QSystem. Devuelve (struct, bits)."""
    bits = []
    for op in ops:
        k = op[0]
        if k == "H":
            struct = struct.apply_gate("H", targets=op[1])
        elif k == "S":
            struct = struct.apply_gate(S_GATE, targets=op[1])
        elif k == "X":
            struct = struct.apply_gate("X", targets=op[1])
        elif k == "T":
            struct = struct.apply_gate(f"P({math.pi / 4!r})", targets=op[1])
        elif k == "TDG":
            struct = struct.apply_gate(f"P({-math.pi / 4!r})", targets=op[1])
        elif k == "RZ":
            struct = struct.apply_gate(f"RZ({op[2]!r})", targets=op[1])
        elif k == "U":
            struct = struct.apply_gate(f"U({op[2]!r},{op[3]!r},{op[4]!r})", targets=op[1])
        elif k == "CX":
            struct = struct.apply_gate("X", targets=op[2], controls=op[1])
        elif k == "CZ":
            struct = struct.apply_gate("Z", targets=op[2], controls=op[1])
        elif k in ("M", "MR"):
            # MR = medir y reinicializar a |0⟩ (corrección clásica con X)
            gen = (lambda: float(rng.random())) if rng is not None else np.random.rand
            struct, m = struct.measure([op[1]], random_generator=gen)
            bits.append(m[op[1]])
            if k == "MR" and m[op[1]]:
                struct = struct.apply_gate("X", targets=op[1])
        else:
            raise ValueError(op)
    return struct, bits


def run(n, ops, structure="registry", seed=0, measure_stats=True):
    """
    Ejecuta `ops` con el núcleo Spheric.  Devuelve un dict con tiempo y métricas.
    structure: "registry" (QRegistry) o "system" (QSystem).
    """
    global STATS
    cls = qj.QRegistry if structure == "registry" else qj.QSystem

    instrument(False)
    t0 = time.perf_counter()
    s = cls(n, doki=sdoki)
    s, bits = apply_ops(s, ops, np.random.default_rng(seed))
    elapsed = time.perf_counter() - t0
    out = {"time_s": elapsed, "bits": bits, "struct": s}

    if measure_stats:
        STATS = Stats()
        sdoki.reset_stats()
        instrument(True)
        try:
            s2 = cls(n, doki=sdoki)
            s2, bits2 = apply_ops(s2, ops, np.random.default_rng(seed))
        finally:
            instrument(False)
        assert bits2 == bits, "la pasada instrumentada debe reproducir la medida"
        out.update(STATS.as_dict())
        STATS = None
        cs = dict(sdoki.STATS)
        out.update(path_diagonal=cs["diagonal"], path_x=cs["x_controlada"],
                   path_block=cs["bloque"], built_block_max=cs["bloque_max"])
        if structure == "registry":
            out.update(nf_metrics(s.reg.nf))
        else:
            # QSystem: agregamos sobre sus registros
            ms = [nf_metrics(r.reg.nf) for r, _ in s.regs if getattr(r, "reg", None) is not None]
            out["entries"] = sum(m["entries"] for m in ms)
            out["largest_comp"] = max((m["largest_comp"] for m in ms), default=0)
            out["quantized_frac"] = (min(m["quantized_frac"] for m in ms) if ms else 1.0)
    return out


def check_against_doki(n, ops, struct_spheric) -> float:
    """Error máximo de amplitud frente a doki (solo circuitos sin medidas, QRegistry)."""
    import doki
    r = qj.QRegistry(n, doki=doki)
    r, _ = apply_ops(r, ops)
    a = r.get_state()
    b = struct_spheric.get_state()
    return float(np.max(np.abs(a - b)))
