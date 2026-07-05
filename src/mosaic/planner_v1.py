"""Baseline planner.

Viterbi over segments × {T, I}. Used to compute the all-transmon and
all-ion forced-species baselines for the three-way comparison the
MOSAIC UI shows. Capacity-aware (skips species that can't hold the whole
register). Not the MOSAIC placement planner — see
:mod:`mosaic.planner_v2` for that.

Tie break: fewer switches, then prefer transmon.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Sequence

from .circuit import Circuit
from .cost import (
    Weights,
    segment_fid_cost,
    segment_time_ms,
    switch_epr,
    switch_fid,
    switch_time_ms,
)
from .params import Params
from .segmenter import Segment


SPECIES = ("T", "I")


@dataclass(frozen=True)
class PlanV1:
    segments: tuple[Segment, ...]
    species: tuple[str, ...]  # length == len(segments); one of {"T","I"}
    cost: float
    fid_units: int
    time_ms: float
    n_switches: int
    epr_pairs: int
    objective: str
    n_qubits: int


def _switch_size(circuit: Circuit) -> int:
    """N for switch_cost: v1 teleports the whole live register."""
    return circuit.n_qubits


def _segment_costs(seg: Segment, params: Params) -> dict[str, tuple[int, float]]:
    """Return {species: (fid_cost, time_ms)} for the segment."""
    return {
        "T": (segment_fid_cost(seg.gates, "T"), segment_time_ms(seg.gates, "T", params)),
        "I": (segment_fid_cost(seg.gates, "I"), segment_time_ms(seg.gates, "I", params)),
    }


def _switch_cost_scalar(N: int, weights: Weights, params: Params) -> float:
    return weights.combine(switch_fid(N), switch_time_ms(N, params))


def _plan_scalar(
    seg_costs: list[dict[str, tuple[int, float]]],
    species: Sequence[str],
    weights: Weights,
    N: int,
    params: Params,
) -> tuple[float, int, float, int, int]:
    """Compute (scalar_cost, fid_units, time_ms, n_switches, epr_pairs)."""
    fid = 0
    t = 0.0
    n_switches = 0
    for i, sp in enumerate(species):
        fc, tc = seg_costs[i][sp]
        fid += fc
        t += tc
        if i > 0 and species[i] != species[i - 1]:
            n_switches += 1
            fid += switch_fid(N)
            t += switch_time_ms(N, params)
    scalar = weights.combine(fid, t)
    return scalar, fid, t, n_switches, n_switches * switch_epr(N)


def viterbi(
    circuit: Circuit,
    segments: list[Segment],
    params: Params,
    objective: str = "mixed:30",
) -> PlanV1:
    """Optimal species assignment via 2-state Viterbi.

    Returns a :class:`PlanV1` whose ``species`` tuple is the argmin under
    the requested objective (parsed by :meth:`Weights.for_objective`).

    Respects per-species capacity: if ``circuit.n_qubits > params.<sp>.qubits``
    then state ``<sp>`` is infeasible for every segment.
    """
    weights = Weights.for_objective(objective)
    N = _switch_size(circuit)
    seg_costs = [_segment_costs(s, params) for s in segments]

    # Feasibility filter: species tags whose capacity fits the whole register.
    feasible_species = tuple(
        sp for sp in SPECIES if params.species(sp).qubits >= circuit.n_qubits
    )
    if not feasible_species:
        raise ValueError(
            f"no v1-feasible species for {circuit.n_qubits} qubits "
            f"(T={params.transmon.qubits}, I={params.ion.qubits})"
        )

    if not segments:
        return PlanV1(
            segments=(), species=(), cost=0.0, fid_units=0, time_ms=0.0,
            n_switches=0, epr_pairs=0, objective=objective, n_qubits=circuit.n_qubits,
        )

    switch_scalar = _switch_cost_scalar(N, weights, params)

    # dp[i][sp] = (best_scalar, best_prev_sp, n_switches, fid, time_ms)
    NEG_INF = float("inf")
    dp_prev: dict[str, tuple[float, str | None, int, int, float]] = {}
    for sp in feasible_species:
        fc, tc = seg_costs[0][sp]
        dp_prev[sp] = (weights.combine(fc, tc), None, 0, fc, tc)

    trace: list[dict[str, str]] = [{}]
    for i in range(1, len(segments)):
        dp_cur: dict[str, tuple[float, str | None, int, int, float]] = {}
        step_trace: dict[str, str] = {}
        for sp in feasible_species:
            fc, tc = seg_costs[i][sp]
            best = None
            best_prev = None
            for prev_sp in feasible_species:
                sw = 0.0 if prev_sp == sp else switch_scalar
                sw_n = 0 if prev_sp == sp else 1
                prev = dp_prev[prev_sp]
                cand_scalar = prev[0] + sw + weights.combine(fc, tc)
                cand_n_sw = prev[2] + sw_n
                cand_fid = prev[3] + fc + (0 if prev_sp == sp else switch_fid(N))
                cand_time = prev[4] + tc + (0.0 if prev_sp == sp else switch_time_ms(N, params))

                # Tie break: strictly less, else fewer switches, else prefer prev being T
                pack = (cand_scalar, cand_n_sw, 0 if prev_sp == "T" else 1)
                if best is None or pack < best[0]:
                    best = (pack, cand_scalar, prev_sp, cand_n_sw, cand_fid, cand_time)

            assert best is not None
            _, sc, prev_sp, nsw, fidv, tv = best
            dp_cur[sp] = (sc, prev_sp, nsw, fidv, tv)
            step_trace[sp] = prev_sp
        dp_prev = dp_cur
        trace.append(step_trace)

    # pick final state
    final_pack = None
    final_sp = None
    for sp in feasible_species:
        sc, _, nsw, fidv, tv = dp_prev[sp]
        pack = (sc, nsw, 0 if sp == "T" else 1)
        if final_pack is None or pack < final_pack:
            final_pack = pack
            final_sp = sp
    assert final_sp is not None
    scalar_final, _, n_switches_final, fid_final, time_final = dp_prev[final_sp]

    # Reconstruct species sequence
    species_rev = [final_sp]
    cur = final_sp
    for i in range(len(segments) - 1, 0, -1):
        cur = trace[i][cur]
        species_rev.append(cur)
    species_seq = tuple(reversed(species_rev))

    epr = n_switches_final * switch_epr(N)
    return PlanV1(
        segments=tuple(segments),
        species=species_seq,
        cost=scalar_final,
        fid_units=fid_final,
        time_ms=time_final,
        n_switches=n_switches_final,
        epr_pairs=epr,
        objective=objective,
        n_qubits=circuit.n_qubits,
    )


def brute_force(
    circuit: Circuit,
    segments: list[Segment],
    params: Params,
    objective: str = "mixed:30",
) -> PlanV1:
    """Enumerate all 2^k assignments (k = len(segments)); pick the argmin.

    Used ONLY for parity test T3. Refuses k > 20 to avoid exploding.
    """
    if len(segments) > 20:
        raise ValueError(f"brute_force: {len(segments)} segments > 20; abort")
    weights = Weights.for_objective(objective)
    N = _switch_size(circuit)
    seg_costs = [_segment_costs(s, params) for s in segments]

    best: tuple[float, int, int, tuple[str, ...], int, float] | None = None
    for combo in product(SPECIES, repeat=len(segments)):
        scalar, fid, t, nsw, _epr = _plan_scalar(seg_costs, combo, weights, N, params)
        # Tie break: (scalar, nsw, prefer_T on FIRST segment)
        prefer_T = 0 if combo[0] == "T" else 1
        pack = (scalar, nsw, prefer_T, combo)
        if best is None or pack < (best[0], best[1], best[2], best[3]):
            best = (scalar, nsw, prefer_T, combo, fid, t)
    assert best is not None
    scalar, nsw, _prefer, combo, fid, t = best
    return PlanV1(
        segments=tuple(segments),
        species=combo,
        cost=scalar,
        fid_units=fid,
        time_ms=t,
        n_switches=nsw,
        epr_pairs=nsw * switch_epr(N),
        objective=objective,
        n_qubits=circuit.n_qubits,
    )
