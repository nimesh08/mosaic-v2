"""Placement planner.

Builds on :mod:`mosaic.partitioner` (windows + Belady residency) and then,
for each gate in the circuit, decides how to execute it:

1. **In place** on whatever machine both operands currently reside on. If
   both are on the same species, this is free (0 EPR).
2. **Migrate** one operand across (1 EPR) so both are on the same species,
   then execute local. May trigger further Belady eviction if the
   destination is full.
3. **Telegate** (1 EPR) — cross-species gate WITHOUT moving residency.

Under the active objective (fidelity / time / mixed:λ / logical-spacetime),
we pick the argmin.

The output :class:`PlanV2` captures the decisions plus the full call list
(MIGRATE / TELEGATE) in program order, and a full ``assign[q][window_idx]``
matrix for the renderer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .capacity import CapacityError, Residency
from .circuit import Circuit, Gate
from .cost import (
    Weights,
    gate_fid_cost,
    gate_time_ms,
    logical_cycle_ms,
    migrate_epr,
    migrate_fid_cost,
    migrate_time_ms,
    phys_per_logical,
    telegate_epr,
    telegate_fid_cost,
    telegate_time_ms,
)
from .params import Params
from .partitioner import PartitionResult, Window, partition


@dataclass
class PlanV2:
    windows: list[Window]
    assign: dict[int, list[str]]  # q -> species per window
    calls: list[dict[str, Any]] = field(default_factory=list)  # MIGRATE/TELEGATE
    gate_decisions: list[dict[str, Any]] = field(default_factory=list)  # per-gate decision log
    cost: float = 0.0
    fid_units: float = 0.0
    time_ms: float = 0.0
    epr_pairs: int = 0
    n_migrations: int = 0
    n_telegates: int = 0
    objective: str = "mixed:30"
    n_qubits: int = 0
    version: str = "v2"

    def to_dict(self) -> dict[str, Any]:
        return dict(
            version=self.version,
            objective=self.objective,
            n_qubits=self.n_qubits,
            windows=[
                dict(idx=w.idx, cols=list(w.cols), demand=sorted(w.demand))
                for w in self.windows
            ],
            assign={str(q): sps for q, sps in self.assign.items()},
            calls=self.calls,
            cost=self.cost,
            fid_units=self.fid_units,
            time_ms=self.time_ms,
            epr_pairs=self.epr_pairs,
            n_migrations=self.n_migrations,
            n_telegates=self.n_telegates,
        )


def _which_window(col: int, windows: list[Window]) -> int | None:
    for w in windows:
        if w.cols[0] <= col <= w.cols[1]:
            return w.idx
    return None


def plan_v2(circuit: Circuit, params: Params, objective: str = "mixed:30") -> PlanV2:
    """Try both ``prefer="T"`` and ``prefer="I"`` and return the cheaper plan.

    This dominates a v1 banded plan on every objective because v1 is a
    special case (single-species assignment ⇒ no MIGRATE/TELEGATE would be
    inserted since demand fits on the ``prefer`` species; if it doesn't,
    v1 is INFEASIBLE, in which case any v2 plan dominates).
    """
    weights = Weights.for_objective(objective)
    best: PlanV2 | None = None
    for prefer in ("T", "I"):
        try:
            candidate = _plan_v2_with_prefer(circuit, params, objective, prefer)
        except CapacityError:
            continue
        if best is None or candidate.cost < best.cost:
            best = candidate
    if best is None:
        raise ValueError("no feasible v2 plan under given capacities")
    return best


def _plan_v2_with_prefer(circuit: Circuit, params: Params, objective: str, prefer: str) -> PlanV2:
    weights = Weights.for_objective(objective)
    part: PartitionResult = partition(circuit, params, prefer=prefer)

    # Full assignment matrix: assign[q][window_idx]
    n = circuit.n_qubits
    assign: dict[int, list[str]] = {q: [] for q in range(n)}
    for w_idx, resid in enumerate(part.residency_per_window):
        for q in range(n):
            assign[q].append(resid.assignment[q])

    # Boundary migrations (compiled by partitioner): append as calls in order.
    calls: list[dict[str, Any]] = []
    fid = 0.0
    time_T = 0.0
    time_I = 0.0

    # Add boundary MIGRATEs first (grouped by boundary column ascending).
    migrate_calls_sorted = sorted(part.migrate_calls, key=lambda c: (c["at_col"], c["q"]))

    # Walk gates in column order; interleave calls at correct boundaries.
    all_events: list[tuple[int, str, Any]] = []
    for mc in migrate_calls_sorted:
        all_events.append((mc["at_col"], "MIGRATE", mc))
    for g in circuit.gates:
        all_events.append((g[0], "GATE", g))

    # sort by col; MIGRATEs go BEFORE the gate of the same col
    all_events.sort(key=lambda e: (e[0], 0 if e[1] == "MIGRATE" else 1))

    # Handoffs live in :attr:`part.handoffs`; they will be handled as TELEGATE
    # per §8.1. Mark those column indices.
    handoff_cols = {g[0] for g in part.handoffs}

    # Simulate residency evolution as we walk.
    if part.residency_per_window:
        residency: dict[int, str] = dict(part.residency_per_window[0].assignment)
    else:
        residency = {q: "T" for q in range(n)}

    gate_decisions: list[dict[str, Any]] = []
    n_migrations = 0
    n_telegates = 0

    for _, kind, payload in all_events:
        if kind == "MIGRATE":
            mc = payload
            residency[mc["q"]] = mc["target"]
            calls.append(dict(mc))
            fid += migrate_fid_cost()
            sync = max(time_T, time_I)
            dt = migrate_time_ms(params)
            time_T = sync + dt
            time_I = sync + dt
            n_migrations += 1
            continue
        g = payload  # (col, a, b)
        col, a, b = g
        sp_a = residency[a]
        sp_b = residency[b]

        if col in handoff_cols:
            # Force TELEGATE for hand-off columns.
            calls.append(dict(op="TELEGATE", col=col, a=a, b=b, sp_a=sp_a, sp_b=sp_b))
            fid += telegate_fid_cost()
            sync = max(time_T, time_I)
            dt = telegate_time_ms(params)
            time_T = sync + dt
            time_I = sync + dt
            n_telegates += 1
            gate_decisions.append(dict(col=col, a=a, b=b, choice="TELEGATE"))
            continue

        # Both on same species: execute in place — free.
        if sp_a == sp_b:
            fid += gate_fid_cost(g, sp_a)  # type: ignore[arg-type]
            dt = gate_time_ms(g, sp_a, params)  # type: ignore[arg-type]
            if sp_a == "T":
                time_T += dt
            else:
                time_I += dt
            gate_decisions.append(dict(col=col, a=a, b=b, choice="LOCAL", species=sp_a))
            continue

        # Cross-species. Price the three options.
        # Option A: TELEGATE (1 EPR, sync barrier). We treat this as: pay
        # telegate cost + execute logical gate on either species (the
        # runtime counts the telegate fid=6 and the gate itself is folded in
        # — we additionally bill the cheaper of the two per-species gate costs,
        # since the gate does happen).
        fidA = telegate_fid_cost() + min(gate_fid_cost(g, "T"), gate_fid_cost(g, "I"))
        tA_extra_sync = max(time_T, time_I) - min(time_T, time_I)  # rough
        tA = telegate_time_ms(params) + max(gate_time_ms(g, "T", params), gate_time_ms(g, "I", params))
        scalarA = weights.combine(fidA, tA)

        # Option B: MIGRATE one operand to the other, execute local. Choose
        # the migration direction with the CHEAPER combined cost. NO Belady
        # here (this is intra-window; boundaries already balanced).
        # Migrate a -> sp_b (execute on sp_b):
        fidB1 = migrate_fid_cost() + gate_fid_cost(g, sp_b)  # type: ignore[arg-type]
        tB1 = migrate_time_ms(params) + gate_time_ms(g, sp_b, params)  # type: ignore[arg-type]
        scalarB1 = weights.combine(fidB1, tB1)
        # Migrate b -> sp_a (execute on sp_a):
        fidB2 = migrate_fid_cost() + gate_fid_cost(g, sp_a)  # type: ignore[arg-type]
        tB2 = migrate_time_ms(params) + gate_time_ms(g, sp_a, params)  # type: ignore[arg-type]
        scalarB2 = weights.combine(fidB2, tB2)

        # Pick argmin
        best_choice = "TELEGATE"
        best_scalar = scalarA
        best_migrate_dir = None
        if scalarB1 < best_scalar:
            best_choice = "MIGRATE_A_TO_B"
            best_scalar = scalarB1
            best_migrate_dir = (a, sp_b)
        if scalarB2 < best_scalar:
            best_choice = "MIGRATE_B_TO_A"
            best_scalar = scalarB2
            best_migrate_dir = (b, sp_a)

        if best_choice == "TELEGATE":
            calls.append(dict(op="TELEGATE", col=col, a=a, b=b, sp_a=sp_a, sp_b=sp_b))
            fid += telegate_fid_cost()
            sync = max(time_T, time_I)
            dt = telegate_time_ms(params)
            time_T = sync + dt
            time_I = sync + dt
            # Also account the gate itself (cheaper species).
            if gate_fid_cost(g, "T") <= gate_fid_cost(g, "I"):
                fid += gate_fid_cost(g, "T")
                time_T += gate_time_ms(g, "T", params)
            else:
                fid += gate_fid_cost(g, "I")
                time_I += gate_time_ms(g, "I", params)
            n_telegates += 1
            gate_decisions.append(dict(col=col, a=a, b=b, choice="TELEGATE"))
        else:
            q_mv, target_sp = best_migrate_dir  # type: ignore[misc]
            residency[q_mv] = target_sp
            calls.append(dict(op="MIGRATE", q=q_mv, target=target_sp, at_col=col, mid_window=True))
            fid += migrate_fid_cost()
            sync = max(time_T, time_I)
            dt = migrate_time_ms(params)
            time_T = sync + dt
            time_I = sync + dt
            n_migrations += 1
            # execute gate locally on target_sp
            sp_now = target_sp
            fid += gate_fid_cost(g, sp_now)  # type: ignore[arg-type]
            dtg = gate_time_ms(g, sp_now, params)  # type: ignore[arg-type]
            if sp_now == "T":
                time_T += dtg
            else:
                time_I += dtg
            gate_decisions.append(dict(col=col, a=a, b=b, choice=best_choice, moved=q_mv, target=target_sp))

    makespan = max(time_T, time_I)
    epr = n_migrations + n_telegates

    # Logical-spacetime term (error-corrected layer): per species,
    # phys_qubits * active time.
    logical_st = 0.0
    if weights.logical_spacetime > 0:
        # Approximate: for each species, active_time = time on that clock;
        # phys_qubits = max qubits ever concurrently on species × phys_per_logical.
        max_T = max((sum(1 for q, s in resid.assignment.items() if s == "T") for resid in part.residency_per_window), default=0)
        max_I = max((sum(1 for q, s in resid.assignment.items() if s == "I") for resid in part.residency_per_window), default=0)
        logical_st = (
            max_T * phys_per_logical(params.transmon) * time_T
            + max_I * phys_per_logical(params.ion) * time_I
        )

    scalar = weights.combine(fid, makespan, logical_st)

    return PlanV2(
        windows=part.windows,
        assign=assign,
        calls=calls,
        gate_decisions=gate_decisions,
        cost=scalar,
        fid_units=fid,
        time_ms=makespan,
        epr_pairs=epr,
        n_migrations=n_migrations,
        n_telegates=n_telegates,
        objective=objective,
        n_qubits=n,
    )
