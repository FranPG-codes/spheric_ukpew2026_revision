"""
spheres/viz.py
==============

Visualización de los 2^N − 1 esferas de Bloch de la forma normal.

El modelo del artículo parametriza cada estado puro de N qubits mediante
2^N − 1 esferas:
  - N esferas individuales: ángulo θ_{∅,i} (latitud del qubit i)
  - 2^N − 1 − N esferas de entrelazamiento: ángulo θ_{S,i} para |S| ≥ 1

Para el caso real (sin fases), cada esfera queda determinada solo por
su ángulo θ (un punto en el círculo, no en la esfera completa), lo que
se visualiza como un punto en la circunferencia del ecuador (φ = 0).

Funciones principales
---------------------
plot_circuit(circuit, ...)       — diagrama del circuito cuántico
plot_spheres(state, ...)         — figura matplotlib con todas las esferas
plot_probabilities(state, ...)   — barras de probabilidad
plot_entanglement_graph(state)   — grafo de entrelazamiento con networkx
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401  (registro del projection)
from typing import Optional

from .state import NormalForm
from .gates import Gate


# ─── Diagrama de circuito ────────────────────────────────────────────────────

def plot_circuit(
    circuit,
    title: str = "",
    figsize: Optional[tuple] = None,
    gate_width: float = 0.8,
    wire_color: str = "#333333",
    gate_color: str = "#1565C0",
    cnot_color: str = "#B71C1C",
    h_color: str = "#1B5E20",
) -> plt.Figure:
    """
    Diagrama gráfico de un circuito cuántico (Circuit o lista de Gate).

    Dibuja los qubits como líneas horizontales y representa las puertas
    con notación estándar de circuitos cuánticos:
      - Ry/X/H : cajas con etiqueta
      - CNOT   : punto de control (●) + círculo de target (⊕)
      - CRy    : punto de control (●) + caja con etiqueta

    Parámetros
    ----------
    circuit    : Circuit o list[Gate] — puertas a dibujar
    title      : título de la figura
    figsize    : tamaño (auto si None)
    gate_width : anchura horizontal de cada columna de puerta
    """
    # Extraer N y lista de gates
    if hasattr(circuit, 'gates') and hasattr(circuit, 'N'):
        N = circuit.N
        gates = circuit.gates
    else:
        gates = list(circuit)
        N = max(
            max([g.target] + list(g.controls.keys())) for g in gates
        ) if gates else 1

    n_gates = len(gates)
    padding = 1.0           # espacio antes/después de puertas
    col_w = gate_width + 0.6   # ancho de columna
    wire_y = {q: float(N - q) for q in range(1, N + 1)}  # q1 arriba

    fig_w = padding * 2 + col_w * n_gates + 1.5
    fig_h = max(2.5, N * 0.9 + 1.0)
    if figsize is not None:
        fig_w, fig_h = figsize

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="#FAFAFA")
    ax.set_xlim(-0.5, fig_w - 0.5)
    ax.set_ylim(-0.7, float(N) - 0.3)
    ax.set_aspect('equal')
    ax.axis('off')

    x_end = padding + col_w * n_gates + 0.5

    # ── Líneas de qubit (wires) ──
    for q in range(1, N + 1):
        y = wire_y[q]
        ax.plot([-0.2, x_end], [y, y], color=wire_color, lw=1.5, zorder=1)
        ax.text(-0.35, y, f"q{q}", ha='right', va='center',
                fontsize=10, fontweight='bold', color=wire_color)
        ax.text(x_end + 0.1, y, f"q{q}", ha='left', va='center',
                fontsize=9, color='#888888')

    # ── Puertas ──
    for col, gate in enumerate(gates):
        x_center = padding + col * col_w + col_w / 2

        tgt_q = gate.target
        tgt_y = wire_y[tgt_q]
        ctrl_qs = dict(gate.controls)

        is_cnot = (
            abs(gate.alpha - np.pi) < 1e-9
            and len(ctrl_qs) >= 1
            and all(v == 1 for v in ctrl_qs.values())
        )

        if not ctrl_qs:
            # ── Puerta local: caja ──
            lbl = _gate_label(gate)
            color = h_color if lbl in ("H", "Hadamard") else gate_color
            _draw_gate_box(ax, x_center, tgt_y, lbl, color, gate_width)

        elif is_cnot:
            # ── CNOT / Toffoli : puntos de control + ⊕ en target ──
            ys_all = [tgt_y] + [wire_y[q] for q in ctrl_qs]
            y_min, y_max = min(ys_all), max(ys_all)
            ax.plot([x_center, x_center], [y_min, y_max],
                    color=cnot_color, lw=1.8, zorder=2)
            # Puntos de control
            for q in ctrl_qs:
                ax.plot(x_center, wire_y[q], 'o',
                        color=cnot_color, ms=10, zorder=3)
            # ⊕ en target
            r = 0.22
            circ = plt.Circle((x_center, tgt_y), r,
                               color='white', ec=cnot_color, lw=1.8, zorder=3)
            ax.add_patch(circ)
            ax.plot([x_center - r, x_center + r], [tgt_y, tgt_y],
                    color=cnot_color, lw=1.5, zorder=4)
            ax.plot([x_center, x_center], [tgt_y - r, tgt_y + r],
                    color=cnot_color, lw=1.5, zorder=4)

        else:
            # ── CRy general: punto de control + caja en target ──
            ys_all = [tgt_y] + [wire_y[q] for q in ctrl_qs]
            y_min, y_max = min(ys_all), max(ys_all)
            ax.plot([x_center, x_center], [y_min, y_max],
                    color=cnot_color, lw=1.8, zorder=2)
            for q, v in ctrl_qs.items():
                marker = 'o' if v == 1 else 's'
                fc = cnot_color if v == 1 else 'white'
                ax.plot(x_center, wire_y[q], marker, color=cnot_color,
                        markerfacecolor=fc, ms=10, zorder=3)
            lbl = _gate_label(gate)
            _draw_gate_box(ax, x_center, tgt_y, lbl, cnot_color, gate_width)

        # Número de paso (pequeño, debajo de la figura)
        ax.text(x_center, -0.55, str(col + 1),
                ha='center', va='top', fontsize=7, color='#AAAAAA')

    # Título
    full_title = title or (
        f"Circuito cuántico  —  {N} qubits,  {n_gates} puertas"
    )
    ax.set_title(full_title, fontsize=11, fontweight='bold',
                 pad=10, color='#222222')

    plt.tight_layout()
    return fig


def _gate_label(gate: Gate) -> str:
    """Etiqueta corta para mostrar en la caja de la puerta."""
    lbl = gate.label or ""
    if lbl.startswith("H("):
        return "H"
    if lbl.startswith("X("):
        return "X"
    if lbl.startswith("Ry("):
        a = gate.alpha
        if abs(a - np.pi / 2) < 1e-9:
            return "Ry\n(π/2)"
        if abs(a - np.pi) < 1e-9:
            return "X"
        return f"Ry\n({a:.3g})"
    if lbl.startswith("CRy(") or lbl.startswith("C0Ry("):
        a = gate.alpha
        if abs(a - np.pi / 2) < 1e-9:
            return "Ry\n(π/2)"
        return f"Ry\n({a:.3g})"
    return lbl[:8] if lbl else "?"


def _draw_gate_box(ax, x: float, y: float, label: str,
                   color: str, width: float = 0.8):
    """Dibuja una caja de puerta centrada en (x, y)."""
    hw = width / 2
    hh = 0.28
    rect = plt.Rectangle((x - hw, y - hh), 2 * hw, 2 * hh,
                          facecolor='white', edgecolor=color,
                          linewidth=2.0, zorder=3)
    ax.add_patch(rect)
    ax.text(x, y, label, ha='center', va='center',
            fontsize=9, fontweight='bold', color=color,
            multialignment='center', zorder=4)


# ─── Esfera individual ───────────────────────────────────────────────────────

def _draw_bloch_sphere(ax, theta: float, phi: float = 0.0,
                       title: str = "", color: str = "#2196F3",
                       label: str = ""):
    """
    Dibuja una esfera de Bloch 3D en el eje `ax` con el punto (theta, phi).

    theta : ángulo polar   (0 = polo norte = |0⟩, π = polo sur = |1⟩)
    phi   : ángulo azimutal (0 en la parte real)
    """
    # Superficie de la esfera (semitransparente)
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 40)
    xs = np.outer(np.cos(u), np.sin(v))
    ys = np.outer(np.sin(u), np.sin(v))
    zs = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(xs, ys, zs, color="#BBDEFB", alpha=0.12, linewidth=0)

    # Ejes y ecuador
    for x, y, z, lbl in [(1.3, 0, 0, "x"), (0, 1.3, 0, "y"), (0, 0, 1.3, "z")]:
        ax.plot([0, x], [0, y], [0, z], "k-", lw=0.5, alpha=0.4)
        ax.text(x, y, z, lbl, fontsize=7, alpha=0.6)
    ax.plot(np.cos(u), np.sin(u), 0, "k--", lw=0.4, alpha=0.25)
    ax.plot(np.cos(u) * 0, np.sin(u), np.cos(u), "k--", lw=0.4, alpha=0.25)

    # Polos
    ax.text(0, 0, 1.15, "|0⟩", ha="center", fontsize=7, color="#555")
    ax.text(0, 0, -1.25, "|1⟩", ha="center", fontsize=7, color="#555")

    # Punto en la esfera
    sx = np.sin(theta) * np.cos(phi)
    sy = np.sin(theta) * np.sin(phi)
    sz = np.cos(theta)
    ax.quiver(0, 0, 0, sx, sy, sz, color=color, linewidth=2,
              arrow_length_ratio=0.15)
    ax.scatter([sx], [sy], [sz], color=color, s=60, zorder=5)

    # Ángulo en la esfera (arco meridiano)
    t_arc = np.linspace(0, theta, 30)
    ax.plot(np.sin(t_arc) * np.cos(phi),
            np.sin(t_arc) * np.sin(phi),
            np.cos(t_arc), color=color, lw=1.2, alpha=0.7)

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_zlim(-1.2, 1.2)
    ax.set_box_aspect([1, 1, 1])
    ax.axis("off")
    ax.set_title(title, fontsize=8, pad=2)
    if label:
        ax.text2D(0.5, -0.05, label, transform=ax.transAxes,
                  ha="center", fontsize=7, color=color)


# ─── Plot principal ──────────────────────────────────────────────────────────

def plot_spheres(
    state: NormalForm,
    figsize: Optional[tuple] = None,
    title: str = "",
    tol: float = 1e-9,
    show_inactive: bool = True,
    cmap_individual: str = "#1565C0",
    cmap_entanglement: str = "#B71C1C",
) -> plt.Figure:
    """
    Visualiza las 2^N − 1 esferas de Bloch de la forma normal.

    Las esferas individuales (q_i) aparecen en una fila superior en azul.
    Las esferas de entrelazamiento (θ_{S,i}) aparecen debajo, en rojo,
    agrupadas por nivel (cardinalidad de S).

    Parámetros
    ----------
    state           : NormalForm a visualizar
    figsize         : tamaño de la figura (auto si None)
    title           : título general de la figura
    tol             : umbral para considerar un ángulo "inactivo"
    show_inactive   : si True, muestra también las esferas con θ ≈ 0
    """
    N = state.N
    theta = state.theta

    # Recopilar todas las esferas
    individual = []    # (theta_val, label)
    entanglement = []  # (S, i, theta_val, label)

    for i in range(1, N + 1):
        val = theta.get((frozenset(), i), 0.0)
        # theta almacena ya θ_i/2; para la esfera visualizamos 2*θ_{∅,i} = θ_i
        individual.append((2 * val, f"q{i}", abs(val) > tol))

    from itertools import combinations
    for i in range(2, N + 1):
        for r in range(1, i):
            for S in combinations(range(1, i), r):
                S_fs = frozenset(S)
                val = theta.get((S_fs, i), 0.0)
                s_str = "{" + ",".join(str(q) for q in sorted(S)) + "}"
                label = f"θ_{s_str},{i}"
                entanglement.append((S_fs, i, val, label, abs(val) > tol))

    # Número de filas de entrelazamiento por nivel
    max_level = N - 1  # cardinalidad máxima de S
    ent_by_level = {}
    for (S_fs, i, val, label, active) in entanglement:
        lvl = len(S_fs)
        ent_by_level.setdefault(lvl, []).append((S_fs, i, val, label, active))

    # Layout
    n_cols = max(N, max(len(v) for v in ent_by_level.values()) if ent_by_level else 1)
    n_rows = 1 + max_level
    if figsize is None:
        figsize = (max(8, n_cols * 2.2), n_rows * 2.5 + 0.8)

    fig = plt.figure(figsize=figsize, facecolor="#FAFAFA")
    if title:
        fig.suptitle(title, fontsize=11, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(n_rows, n_cols, figure=fig,
                           hspace=0.5, wspace=0.1)

    # Fila 0: esferas individuales
    for col, (angle, lbl, active) in enumerate(individual):
        col_offset = (n_cols - N) // 2 + col
        ax = fig.add_subplot(gs[0, col_offset], projection="3d")
        color = cmap_individual if (active or show_inactive) else "#CCCCCC"
        _draw_bloch_sphere(ax, angle if (active or show_inactive) else 0.0,
                           title=f"Qubit {col+1}", color=color,
                           label=f"θ={angle:.3f} rad")

    # Filas 1+: esferas de entrelazamiento por nivel
    for lvl in range(1, max_level + 1):
        row_spheres = ent_by_level.get(lvl, [])
        row_count = len(row_spheres)
        col_start = (n_cols - row_count) // 2
        for j, (S_fs, i, val, label, active) in enumerate(row_spheres):
            ax = fig.add_subplot(gs[lvl, col_start + j], projection="3d")
            if not active and not show_inactive:
                ax.axis("off")
                ax.set_title(label, fontsize=7, color="#AAAAAA")
                continue
            color = cmap_entanglement if active else "#FFCDD2"
            # Para entrelazamiento: θ_{S,i} ya no tiene factor 1/2
            _draw_bloch_sphere(ax, float(val), title=label, color=color,
                               label=f"θ={val:.3f} rad")

    # Etiqueta de niveles
    level_labels = ["Individual"] + [f"Nivel {k}" for k in range(1, max_level + 1)]
    for row, lbl in enumerate(level_labels):
        fig.text(0.01, 1 - (row + 0.5) / n_rows, lbl,
                 va="center", fontsize=8, color="#555", rotation=90,
                 transform=fig.transFigure)

    return fig


# ─── Probabilidades ──────────────────────────────────────────────────────────

def plot_probabilities(
    state: NormalForm,
    title: str = "Distribución de probabilidades",
    figsize: Optional[tuple] = None,
    color: str = "#1565C0",
    threshold: float = 0.0,
) -> plt.Figure:
    """
    Gráfico de barras con las probabilidades de cada estado de la base.

    threshold : solo muestra estados con probabilidad > threshold
    """
    N = state.N
    probs = state.probabilities()
    if figsize is None:
        figsize = (max(6, min(2 ** N * 0.5, 16)), 4)

    items = [(k, v) for k, v in sorted(probs.items()) if v > threshold]
    labels = [k for k, _ in items]
    values = [v for _, v in items]

    fig, ax = plt.subplots(figsize=figsize, facecolor="#FAFAFA")
    bars = ax.bar(labels, values, color=color, alpha=0.82, edgecolor="white")
    ax.set_xlabel("Estado de la base |x⟩", fontsize=9)
    ax.set_ylabel("Probabilidad", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_ylim(0, min(1.05, max(values) * 1.15) if values else 1.05)
    ax.grid(axis="y", alpha=0.3)

    # Etiquetas de valor sobre las barras significativas
    for bar, val in zip(bars, values):
        if val > 0.02:
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    plt.xticks(rotation=45 if len(labels) > 8 else 0, ha="right", fontsize=8)
    plt.tight_layout()
    return fig


# ─── Grafo de entrelazamiento ────────────────────────────────────────────────

def plot_entanglement_graph(
    state: NormalForm,
    figsize: Optional[tuple] = None,
    title: str = "Grafo de entrelazamiento",
    tol: float = 1e-9,
) -> plt.Figure:
    """
    Visualiza el grafo de entrelazamiento del estado.
    Requiere networkx (pip install networkx).
    """
    try:
        import networkx as nx
    except ImportError:
        raise ImportError("plot_entanglement_graph requiere networkx: pip install networkx")

    N = state.N
    graph_data = state.entanglement_graph(tol)
    G = nx.Graph()
    G.add_nodes_from(range(1, N + 1))
    for (a, b, w) in graph_data["edges"]:
        if G.has_edge(a, b):
            G[a][b]["weight"] += abs(w)
        else:
            G.add_edge(a, b, weight=abs(w))

    if figsize is None:
        figsize = (max(4, N * 1.2), max(3, N * 1.0))

    fig, ax = plt.subplots(figsize=figsize, facecolor="#FAFAFA")
    pos = nx.circular_layout(G)
    weights = [G[u][v]["weight"] for u, v in G.edges()]
    max_w = max(weights) if weights else 1.0

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=700,
                           node_color="#1565C0", alpha=0.9)
    nx.draw_networkx_labels(G, pos, ax=ax,
                            labels={i: f"q{i}" for i in G.nodes()},
                            font_color="white", font_size=9)
    if weights:
        nx.draw_networkx_edges(G, pos, ax=ax,
                               width=[2 + 4 * w / max_w for w in weights],
                               edge_color="#B71C1C", alpha=0.7)
        edge_labels = {(u, v): f"{G[u][v]['weight']:.2f}" for u, v in G.edges()}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                     ax=ax, font_size=7)

    comps = state.entanglement_components(tol)
    comp_str = " | ".join("[" + ",".join(f"q{q}" for q in c) + "]" for c in comps)
    ax.set_title(f"{title}\nComponentes: {comp_str}", fontsize=9)
    ax.axis("off")
    plt.tight_layout()
    return fig
