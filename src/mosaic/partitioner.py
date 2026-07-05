"""Time-sliced partitioner.

**Goal**: given a circuit and per-machine ``qubits`` capacity, produce:

* a list of :class:`Window` s (each holding a contiguous column range with
  a stable "hot" qubit set),
* a per-qubit species assignment matrix ``assign[q][window_idx] ∈ {"T","I"}``,
* the list of MIGRATE calls implied by residency changes at window boundaries.

The eviction policy is **Belady = furthest next use** — the compiler has the
full future so it can compute exact next-use distances (Belady 1966).

The window boundaries themselves are placed at *activity change-points*: a
new window starts whenever the set of qubits touched in the next column
would change the "hot set" projection (approximation: we detect single-gate
"hand-off" columns and put them BETWEEN windows so they become TELEGATEs).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .capacity import CapacityError, Residency
from .circuit import Circuit, Gate
from .params import Params
from .profiler import Profile, profile


# ---------- data ----------


@dataclass(frozen=True)
class Window:
    idx: int
    cols: tuple[int, int]  # inclusive
    gates: tuple[Gate, ...]
    demand: frozenset[int]  # qubits touched in this window


# A "call" is a runtime event scheduled between/inside windows.
CallDict = dict[str, Any]


@dataclass
class PartitionResult:
    windows: list[Window]
    handoffs: list[Gate]  # single gates between windows that become TELEGATEs
    residency_per_window: list[Residency]  # residency active during window i
    migrate_calls: list[CallDict]  # MIGRATE events at window boundaries


# ---------- window building ----------


def _compute_hot_windows(prof: Profile, transmon_capacity: int) -> tuple[list[Window], list[Gate]]:
    """Group columns into windows separated by isolated 'hand-off' columns.

    A hand-off column is a single-gate column whose qubits straddle two
    "hot clusters" — i.e. a column that would force a residency swap even
    though most qubits are inactive. We treat those as TELEGATE candidates
    and exclude them from the surrounding windows.

    Algorithm:
    * Walk the columns in order.
    * Maintain a rolling "hot set" (union of qubits touched in the current run).
    * If a column's gates would push the hot set OVER ``transmon_capacity``,
      AND the column has exactly ONE gate whose two qubits are BOTH not in
      the current hot set, close the current window BEFORE that column and
      record the column as a hand-off.
    """
    hot_set: set[int] = set()
    cur_cols: list[Any] = []  # list of ColumnProfile
    windows: list[Window] = []
    handoffs: list[Gate] = []

    def close():
        nonlocal cur_cols, hot_set
        if not cur_cols:
            return
        gates: list[Gate] = []
        for cp in cur_cols:
            gates.extend(cp.gates)
        c_lo = cur_cols[0].col
        c_hi = cur_cols[-1].col
        demand = {q for g in gates for q in (g[1], g[2])}
        windows.append(
            Window(
                idx=len(windows),
                cols=(c_lo, c_hi),
                gates=tuple(gates),
                demand=frozenset(demand),
            )
        )
        cur_cols = []
        hot_set = set()

    for cp in prof.columns:
        col_qubits = {q for g in cp.gates for q in (g[1], g[2])}
        candidate = hot_set | col_qubits
        # Detect single-gate hand-off: one gate that connects a qubit IN
        # the hot set to a qubit OUTSIDE the hot set (i.e. the gate crosses
        # a cluster boundary). Only relevant when the current window is
        # non-empty.
        is_single_gate = len(cp.gates) == 1
        in_out_cross = False
        if is_single_gate and cur_cols:
            g = cp.gates[0]
            a, b = g[1], g[2]
            in_hot = {a, b} & hot_set
            out_hot = {a, b} - hot_set
            # Hand-off ⇔ exactly one endpoint in hot_set, one outside AND
            # the outside qubit does NOT extend the current hot window
            # without evicting: check that adding both qubits would push
            # over T capacity.
            if len(in_hot) == 1 and len(out_hot) == 1:
                would_size = len(candidate)
                if would_size > transmon_capacity:
                    in_out_cross = True

        if in_out_cross:
            close()
            handoffs.append(cp.gates[0])
            continue

        # If accepting this column would grow hot_set beyond transmon capacity
        # AND the newly introduced qubits are disjoint from hot_set, split.
        newly_added = col_qubits - hot_set
        if (
            hot_set
            and newly_added
            and len(hot_set) + len(newly_added) > transmon_capacity
            and len(hot_set & col_qubits) == 0
        ):
            close()

        cur_cols.append(cp)
        hot_set = candidate

    close()

    return windows, handoffs


# ---------- Belady ----------


def _next_use(q: int, from_col: int, all_gates: tuple[Gate, ...]) -> int:
    """Return the column index of the NEXT use of qubit ``q`` at column ≥ ``from_col``,
    or a very large sentinel if it never occurs again."""
    for (c, a, b) in all_gates:
        if c < from_col:
            continue
        if a == q or b == q:
            return c
    return 10 ** 9


# ---------- main partition ----------


def partition(circuit: Circuit, params: Params, prefer: str = "T") -> PartitionResult:
    """Compute windows + per-window residency using Belady eviction.

    ``prefer`` is the species that should hold as much of the working set as
    possible in the FIRST window. Callers pick this based on the objective
    (planner uses ``"I"`` for fidelity, ``"T"`` for time-heavy objectives).

    Window splitting is based on the capacity of the ``prefer`` species —
    if the whole live set fits on ``prefer``, no window splits are needed.
    """
    prof = profile(circuit)
    prefer_cap = params.species(prefer).qubits
    windows, handoffs = _compute_hot_windows(prof, transmon_capacity=prefer_cap)

    # Initial residency (before window 0): put as many qubits as possible on
    # transmon (fast machine) in numeric order.
    residency_per_window: list[Residency] = []
    migrate_calls: list[CallDict] = []

    all_gates = circuit.gates
    n = circuit.n_qubits

    # Start: give W1's demand priority on transmon; overflow onto ion.
    if not windows:
        # trivial: everything on ``prefer`` if it fits, else spill to other
        base = Residency(params=params)
        prefer_cap = params.species(prefer).qubits
        other = "I" if prefer == "T" else "T"
        for q in range(n):
            base.set_species(q, prefer if q < prefer_cap else other)
        residency_per_window.append(base)
        return PartitionResult(
            windows=[],
            handoffs=handoffs,
            residency_per_window=residency_per_window,
            migrate_calls=[],
        )

    T_cap = params.transmon.qubits
    I_cap = params.ion.qubits

    # Initial residency: put as many demand qubits as possible on ``prefer``,
    # subject to capacity; remaining on the other species.
    other = "I" if prefer == "T" else "T"
    other_cap = params.species(other).qubits
    prefer_cap = params.species(prefer).qubits

    def _initial_residency() -> Residency:
        r = Residency(params=params)
        w0 = windows[0]
        placed_prefer: list[int] = []
        placed_other: list[int] = []
        for q in sorted(w0.demand):
            if len(placed_prefer) < prefer_cap:
                placed_prefer.append(q)
                r.set_species(q, prefer)
            else:
                placed_other.append(q)
                r.set_species(q, other)
        for q in range(n):
            if q not in r.assignment:
                # cold qubits go on ``other`` (typically ion — bigger capacity)
                r.set_species(q, other)
        r.check(at_col=w0.cols[0])
        return r

    cur = _initial_residency()
    residency_per_window.append(cur)

    for i in range(1, len(windows)):
        prev_win = windows[i - 1]
        cur_win = windows[i]
        # Belady: qubits in demand[i] should live on ``prefer`` (or as many as fit).
        target = cur.clone()

        want_on_prefer = set(cur_win.demand)
        if len(want_on_prefer) > prefer_cap:
            demand_sorted = sorted(
                want_on_prefer,
                key=lambda q: _next_use(q, cur_win.cols[0], all_gates),
            )
            want_on_prefer = set(demand_sorted[:prefer_cap])

        arrivals = want_on_prefer - target.qubits_on(prefer)
        current_prefer = target.qubits_on(prefer)
        residents_can_leave = current_prefer - want_on_prefer
        residents_by_belady = sorted(
            residents_can_leave,
            key=lambda q: -_next_use(q, cur_win.cols[0], all_gates),  # farthest first
        )
        for q in arrivals:
            target.set_species(q, prefer)
        idx = 0
        while target.n_on(prefer) > prefer_cap:
            if idx >= len(residents_by_belady):
                raise CapacityError(
                    f"Belady exhausted at window {cur_win.idx} col {cur_win.cols[0]}"
                )
            evictee = residents_by_belady[idx]
            idx += 1
            target.set_species(evictee, other)

        target.check(at_col=cur_win.cols[0])

        # Diff for MIGRATE calls: qubits whose species changed.
        for q in range(n):
            if cur.assignment[q] != target.assignment[q]:
                migrate_calls.append(
                    dict(
                        op="MIGRATE",
                        q=q,
                        target=target.assignment[q],
                        at_col=cur_win.cols[0],
                        boundary_between=(prev_win.idx, cur_win.idx),
                    )
                )

        cur = target
        residency_per_window.append(cur)

    return PartitionResult(
        windows=windows,
        handoffs=handoffs,
        residency_per_window=residency_per_window,
        migrate_calls=migrate_calls,
    )
