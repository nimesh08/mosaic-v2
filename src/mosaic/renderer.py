"""Renderer.

Produces:
* Plain input circuit SVG (uncoloured gate grid).
* Baseline SVG: horizontal bands per segment coloured by species, with
  vertical SWITCH barriers annotated with N dots.
* Heterogeneous checkerboard SVG: per-qubit horizontal lanes coloured by
  residency in each window, with MIGRATE dots and TELEGATE marks.

Uses matplotlib (Agg backend so it works headless).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from .circuit import Circuit
from .planner_v1 import PlanV1
from .segmenter import Segment


COLOR_T = "#4C9EEB"
COLOR_I = "#F5A742"
COLOR_SWITCH = "#333333"
COLOR_MIGRATE = "#7040D0"
COLOR_TELEGATE = "#C0393E"


def _species_color(sp: str) -> str:
    return COLOR_T if sp == "T" else COLOR_I


def render_v1(circuit: Circuit, plan: PlanV1, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    lo, hi = circuit.column_range if circuit.gates else (1, 1)
    cols_span = max(1, hi - lo + 1)
    fig_w = min(20.0, max(8.0, cols_span * 0.4))
    fig, ax = plt.subplots(figsize=(fig_w, 3.6))

    # Draw segment bands
    for i, seg in enumerate(plan.segments):
        c_lo, c_hi = seg.cols
        color = _species_color(plan.species[i])
        rect = mpatches.Rectangle(
            (c_lo - 0.5, 0.0), (c_hi - c_lo + 1), 1.0,
            facecolor=color, edgecolor="black", linewidth=0.8, alpha=0.85,
        )
        ax.add_patch(rect)
        ax.text(
            (c_lo + c_hi) / 2, 0.5,
            f"S{i+1}\n{plan.species[i]} | {seg.klass}\n{seg.n_gates}g",
            ha="center", va="center", fontsize=8, color="white", fontweight="bold",
        )

    # Draw switch barriers
    for i in range(1, len(plan.segments)):
        if plan.species[i] != plan.species[i - 1]:
            x = plan.segments[i].cols[0] - 0.5
            ax.axvline(x=x, color=COLOR_SWITCH, linestyle="--", linewidth=1.6)
            # N dots for teleported qubits
            for k in range(circuit.n_qubits):
                y = 1.05 + 0.05 * k
                ax.plot(x, y, marker="o", color=COLOR_SWITCH, markersize=3.5)
            ax.text(
                x, 1.05 + 0.05 * circuit.n_qubits + 0.05,
                f"SWITCH→{plan.species[i]}\nN={circuit.n_qubits}",
                ha="center", va="bottom", fontsize=7, color=COLOR_SWITCH,
            )

    # Draw individual CX marks (small tick marks)
    for seg in plan.segments:
        for (col, a, b) in seg.gates:
            ax.plot(col, -0.05, marker="|", color="black", markersize=8, alpha=0.5)

    ax.set_xlim(lo - 1, hi + 1)
    ax.set_ylim(-0.3, 2.5)
    ax.set_yticks([])
    ax.set_xlabel("column")
    ax.set_title(
        f"MOSAIC v1 plan  |  {plan.objective}  |  "
        f"cost={plan.cost:.4g}  fid={plan.fid_units}  "
        f"time={plan.time_ms:.4g} ms  switches={plan.n_switches}  EPR={plan.epr_pairs}"
    )

    legend_handles = [
        mpatches.Patch(color=COLOR_T, label="transmon (T)"),
        mpatches.Patch(color=COLOR_I, label="ion (I)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    return out_path


def render_circuit_plain(circuit: Circuit, out_path: str | Path) -> Path:
    """Render the ORIGINAL circuit as a clean gate grid — no species colouring.

    Qubit rows (horizontal lines), a small tick per column, and a vertical
    connector between the two qubits of each CX with filled/open dots on the
    endpoints. Used for the "Original circuit" panel on the home page.
    """
    out_path = Path(out_path)
    if circuit.gates:
        lo, hi = circuit.column_range
    else:
        lo, hi = 0, 0
    n = circuit.n_qubits
    cols_span = max(1, hi - lo + 1)
    fig_w = min(20.0, max(6.0, cols_span * 0.34))
    fig, ax = plt.subplots(figsize=(fig_w, 0.5 + n * 0.36))

    # Qubit horizontal wires
    for q in range(n):
        ax.plot([lo - 0.4, hi + 0.4], [q, q], color="#222", linewidth=0.9)
        ax.text(lo - 0.7, q, f"q{q}", ha="right", va="center",
                fontsize=10, family="monospace", color="#222")

    # Gates: solid dot on control, open circle on target, vertical connector.
    for (col, a, b) in circuit.gates:
        y_top, y_bot = min(a, b), max(a, b)
        ax.plot([col, col], [y_top, y_bot], color="#111", linewidth=1.3)
        # control = a (first index), target = b — conventional
        ax.plot(col, a, marker="o", color="#111", markersize=6.5)
        ax.plot(col, b, marker="o", color="white", markersize=8.5,
                markeredgecolor="#111", markeredgewidth=1.3)

    # Column tick marks along the bottom
    for c in range(lo, hi + 1):
        ax.plot(c, -0.6, marker="|", color="#555", markersize=6)
        if cols_span <= 30 or (c - lo) % max(1, cols_span // 15) == 0:
            ax.text(c, -0.9, str(c), ha="center", va="top", fontsize=7, color="#666")

    ax.set_xlim(lo - 1.2, hi + 0.8)
    ax.set_ylim(-1.4, n - 0.4)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        f"Original circuit  |  {n} qubits  |  {circuit.n_gates} CX gates  |  cols {lo}–{hi}",
        fontsize=10, color="#333",
    )

    fig.tight_layout()
    fig.savefig(out_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    return out_path


def render_v2(circuit: Circuit, plan: "PlanV2", out_path: str | Path) -> Path:  # noqa: F821
    """Checkerboard: per-qubit lanes colored by residency in each window."""
    from .partitioner import Window

    out_path = Path(out_path)
    lo, hi = circuit.column_range if circuit.gates else (1, 1)
    windows: list[Window] = plan.windows  # type: ignore[attr-defined]
    n = circuit.n_qubits

    fig_w = min(20.0, max(8.0, (hi - lo + 1) * 0.4))
    fig, ax = plt.subplots(figsize=(fig_w, 0.5 + n * 0.3))

    for w in windows:
        c_lo, c_hi = w.cols
        for q in range(n):
            sp = plan.assign[q][w.idx]  # type: ignore[attr-defined]
            color = _species_color(sp)
            rect = mpatches.Rectangle(
                (c_lo - 0.5, q - 0.4), (c_hi - c_lo + 1), 0.8,
                facecolor=color, edgecolor="black", linewidth=0.5, alpha=0.75,
            )
            ax.add_patch(rect)
        ax.text(
            (c_lo + c_hi) / 2, n - 0.05,
            f"W{w.idx + 1}\ncols {c_lo}-{c_hi}",
            ha="center", va="bottom", fontsize=8,
        )

    # MIGRATE markers
    for call in getattr(plan, "calls", ()):
        if call["op"] == "MIGRATE":
            col = call.get("at_col", 0)
            q = call["q"]
            ax.plot(col, q, marker="o", color=COLOR_MIGRATE, markersize=8)
            ax.text(col, q + 0.3, "M", ha="center", va="bottom", fontsize=6, color=COLOR_MIGRATE)
        elif call["op"] == "TELEGATE":
            col = call["col"]
            a = call["a"]
            b = call["b"]
            ax.annotate(
                "T", xy=(col, (a + b) / 2), ha="center", va="center",
                fontsize=8, color=COLOR_TELEGATE, fontweight="bold",
            )
            ax.plot([col, col], [a, b], color=COLOR_TELEGATE, linewidth=1.5, linestyle="-.")

    ax.set_xlim(lo - 1, hi + 1)
    ax.set_ylim(-1, n + 0.5)
    ax.set_yticks(list(range(n)))
    ax.set_yticklabels([f"q{q}" for q in range(n)])
    ax.set_xlabel("column")
    ax.invert_yaxis()

    ax.set_title(
        f"MOSAIC v2 plan  |  {plan.objective}  |  cost={plan.cost:.4g}  "
        f"migrations={plan.n_migrations}  telegates={plan.n_telegates}  "
        f"EPR={plan.epr_pairs}"
    )
    legend_handles = [
        mpatches.Patch(color=COLOR_T, label="transmon (T)"),
        mpatches.Patch(color=COLOR_I, label="ion (I)"),
        mpatches.Patch(color=COLOR_MIGRATE, label="MIGRATE"),
        mpatches.Patch(color=COLOR_TELEGATE, label="TELEGATE"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    return out_path
    """Checkerboard: per-qubit lanes colored by residency in each window."""
    from .partitioner import Window

    out_path = Path(out_path)
    lo, hi = circuit.column_range if circuit.gates else (1, 1)
    windows: list[Window] = plan.windows  # type: ignore[attr-defined]
    n = circuit.n_qubits

    fig_w = min(20.0, max(8.0, (hi - lo + 1) * 0.4))
    fig, ax = plt.subplots(figsize=(fig_w, 0.5 + n * 0.3))

    for w in windows:
        c_lo, c_hi = w.cols
        for q in range(n):
            sp = plan.assign[q][w.idx]  # type: ignore[attr-defined]
            color = _species_color(sp)
            rect = mpatches.Rectangle(
                (c_lo - 0.5, q - 0.4), (c_hi - c_lo + 1), 0.8,
                facecolor=color, edgecolor="black", linewidth=0.5, alpha=0.75,
            )
            ax.add_patch(rect)
        ax.text(
            (c_lo + c_hi) / 2, n - 0.05,
            f"W{w.idx + 1}\ncols {c_lo}-{c_hi}",
            ha="center", va="bottom", fontsize=8,
        )

    # MIGRATE markers
    for call in getattr(plan, "calls", ()):
        if call["op"] == "MIGRATE":
            col = call.get("at_col", 0)
            q = call["q"]
            ax.plot(col, q, marker="o", color=COLOR_MIGRATE, markersize=8)
            ax.text(col, q + 0.3, "M", ha="center", va="bottom", fontsize=6, color=COLOR_MIGRATE)
        elif call["op"] == "TELEGATE":
            col = call["col"]
            a = call["a"]
            b = call["b"]
            ax.annotate(
                "T", xy=(col, (a + b) / 2), ha="center", va="center",
                fontsize=8, color=COLOR_TELEGATE, fontweight="bold",
            )
            ax.plot([col, col], [a, b], color=COLOR_TELEGATE, linewidth=1.5, linestyle="-.")

    ax.set_xlim(lo - 1, hi + 1)
    ax.set_ylim(-1, n + 0.5)
    ax.set_yticks(list(range(n)))
    ax.set_yticklabels([f"q{q}" for q in range(n)])
    ax.set_xlabel("column")
    ax.invert_yaxis()

    ax.set_title(
        f"MOSAIC v2 plan  |  {plan.objective}  |  cost={plan.cost:.4g}  "
        f"migrations={plan.n_migrations}  telegates={plan.n_telegates}  "
        f"EPR={plan.epr_pairs}"
    )
    legend_handles = [
        mpatches.Patch(color=COLOR_T, label="transmon (T)"),
        mpatches.Patch(color=COLOR_I, label="ion (I)"),
        mpatches.Patch(color=COLOR_MIGRATE, label="MIGRATE"),
        mpatches.Patch(color=COLOR_TELEGATE, label="TELEGATE"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    return out_path
