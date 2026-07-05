"""Crossover sweep tool.

Grid over ``(epr_rate_hz, link_fidelity)`` and, for each grid point, compare
the MOSAIC plan's cost against the best-homogeneous baseline (all-T or all-I).
Renders a heatmap of the advantage ratio and the categorical plan class.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .circuit import Circuit
from .cost import Weights
from .params import Link, Params, load_params
from .planner_v1 import viterbi
from .planner_v2 import plan_v2
from .segmenter import segment


@dataclass
class SweepResult:
    epr_rates: list[float]
    link_fids: list[float]
    advantage: np.ndarray  # shape (len(fids), len(rates))
    plan_class: np.ndarray  # 0=all-T, 1=all-I, 2=mixed


def crossover_sweep(
    circuit: Circuit,
    base_params: Params,
    objective: str = "mixed:30",
    epr_rates: list[float] | None = None,
    link_fids: list[float] | None = None,
) -> SweepResult:
    epr_rates = epr_rates or [1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10]
    link_fids = link_fids or [0.9, 0.99, 0.999, 0.9999]
    weights = Weights.for_objective(objective)

    adv = np.zeros((len(link_fids), len(epr_rates)))
    cls = np.zeros((len(link_fids), len(epr_rates)), dtype=int)

    for i, lf in enumerate(link_fids):
        for j, rate in enumerate(epr_rates):
            p = Params(
                transmon=base_params.transmon,
                ion=base_params.ion,
                link=Link(
                    epr_rate_hz=rate,
                    link_fidelity=lf,
                    teleport_local_ms=base_params.link.teleport_local_ms,
                    classical_latency_ms=base_params.link.classical_latency_ms,
                    comm_qubits_per_side=base_params.link.comm_qubits_per_side,
                ),
            )
            plan = plan_v2(circuit, p, objective=objective)

            # Best-homogeneous baseline: v1 forced to a single species, no switches.
            from .report import _forced_plan
            segs = segment(circuit)
            best_hom = min(
                _forced_plan(circuit, segs, p, sp, objective).cost
                for sp in ("T", "I")
                if p.species(sp).qubits >= circuit.n_qubits
            )
            adv[i, j] = (best_hom - plan.cost) / max(best_hom, 1e-9)

            # Classify
            spset_first = {sps[0] for sps in plan.assign.values()}
            spset_last = {sps[-1] for sps in plan.assign.values()}
            n_mig = plan.n_migrations + plan.n_telegates
            if n_mig == 0 and len(spset_first) == 1 and "T" in spset_first:
                cls[i, j] = 0
            elif n_mig == 0 and len(spset_first) == 1 and "I" in spset_first:
                cls[i, j] = 1
            else:
                cls[i, j] = 2

    return SweepResult(epr_rates=epr_rates, link_fids=link_fids, advantage=adv, plan_class=cls)


def render_heatmap(result: SweepResult, out_path: str | Path, title: str = "") -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    im1 = ax1.imshow(
        result.advantage, aspect="auto", origin="lower",
        extent=[np.log10(min(result.epr_rates)), np.log10(max(result.epr_rates)),
                min(result.link_fids), max(result.link_fids)],
        cmap="viridis",
    )
    ax1.set_xlabel("log10 epr_rate_hz")
    ax1.set_ylabel("link_fidelity")
    ax1.set_title("Advantage ratio (v2 vs best homogeneous)")
    fig.colorbar(im1, ax=ax1, label="(best_hom - v2)/best_hom")

    im2 = ax2.imshow(
        result.plan_class, aspect="auto", origin="lower",
        extent=[np.log10(min(result.epr_rates)), np.log10(max(result.epr_rates)),
                min(result.link_fids), max(result.link_fids)],
        cmap="viridis", vmin=0, vmax=2,
    )
    ax2.set_xlabel("log10 epr_rate_hz")
    ax2.set_ylabel("link_fidelity")
    ax2.set_title("Plan class (0=all-T, 1=all-I, 2=mixed)")
    fig.colorbar(im2, ax=ax2, ticks=[0, 1, 2])

    fig.suptitle(title or "crossover sweep")
    fig.tight_layout()
    out_path = Path(out_path)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
