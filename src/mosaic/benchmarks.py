"""Benchmarks - folder-loop CSV writer and lambda-sweep transition plot."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .circuit import Circuit
from .params import Params, load_params
from .planner_v1 import viterbi
from .segmenter import segment


def bench_folder(folder: str | Path, params: Params, out_csv: str | Path) -> Path:
    folder = Path(folder)
    rows: list[dict] = []
    for path in sorted(folder.glob("*.json")):
        c = Circuit.from_json(path)
        segs = segment(c)
        for obj in ("fidelity", "time", "mixed:30"):
            plan = viterbi(c, segs, params, objective=obj)
            rows.append(
                dict(
                    fixture=path.name,
                    objective=obj,
                    n_qubits=c.n_qubits,
                    n_gates=c.n_gates,
                    fid_units=plan.fid_units,
                    time_ms=plan.time_ms,
                    n_switches=plan.n_switches,
                    epr_pairs=plan.epr_pairs,
                    cost=plan.cost,
                    species="".join(plan.species),
                )
            )
    out_csv = Path(out_csv)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return out_csv


def lambda_sweep(
    circuit: Circuit,
    params: Params,
    lambdas: list[float],
    out_png: str | Path,
) -> Path:
    segs = segment(circuit)
    n_switches = []
    costs = []
    species_first = []
    for lam in lambdas:
        plan = viterbi(circuit, segs, params, objective=f"mixed:{lam}")
        n_switches.append(plan.n_switches)
        costs.append(plan.cost)
        species_first.append(plan.species[0] if plan.species else "?")

    # Monotone check: cost should be non-decreasing in λ.
    for i in range(1, len(costs)):
        assert costs[i] >= costs[i - 1] - 1e-9, (lambdas[i], costs[i], costs[i - 1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(lambdas, costs, marker="o")
    ax1.set_xscale("log")
    ax1.set_xlabel("λ (time weight)")
    ax1.set_ylabel("scalar cost (fid + λ·ms)")
    ax1.set_title("λ sweep: cost")
    ax1.grid(True, alpha=0.3)

    ax2.plot(lambdas, n_switches, marker="s", color="tab:red")
    ax2.set_xscale("log")
    ax2.set_xlabel("λ")
    ax2.set_ylabel("# switches")
    ax2.set_title("λ sweep: switch count (transition all-I → all-T)")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"λ sweep on {circuit.n_qubits} qubits, {circuit.n_gates} gates. "
        f"species@first: {'→'.join(species_first)}"
    )
    fig.tight_layout()
    out_png = Path(out_png)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
