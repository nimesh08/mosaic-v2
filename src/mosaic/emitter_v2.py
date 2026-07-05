"""Emitter - lowers a placement plan into an ISA program.

Takes a :class:`PlanV2` and produces a linear ISA :class:`Program`:

INIT_H → interleaved stream of {CX, MIGRATE, TELEGATE} in program order → HALT.

Validates that at every CX, both operands are resident on the SAME species
(raises :class:`ResidencyError` otherwise).
"""
from __future__ import annotations

from typing import Any

from .circuit import Circuit
from .isa import CX, Halt, InitH, Migrate, Program, Telegate
from .planner_v2 import PlanV2


class ResidencyError(RuntimeError):
    pass


def emit_v2(circuit: Circuit, plan: PlanV2) -> Program:
    n = circuit.n_qubits
    insts: list[Any] = [InitH(qubits=tuple(range(n)))]

    # Iterate through the SAME event order the planner used.
    if plan.windows:
        residency: dict[int, str] = {q: plan.assign[q][0] for q in range(n)}
    else:
        residency = {q: "T" for q in range(n)}

    # Sort events: MIGRATEs at boundaries + gates.
    call_events: list[tuple[int, int, str, Any]] = []
    # calls have 'at_col' if MIGRATE, 'col' if TELEGATE
    for i, c in enumerate(plan.calls):
        col = c.get("col") if c["op"] == "TELEGATE" else c["at_col"]
        # keep original order for tie-breaks (i)
        call_events.append((col, i, c["op"], c))
    for g in circuit.gates:
        call_events.append((g[0], -1, "GATE", g))

    # Order: at the same col, MIGRATEs (op=MIGRATE) BEFORE the gate; TELEGATEs
    # come with the col of the gate they replace.
    def _key(e):
        col, order_hint, kind, _ = e
        if kind == "MIGRATE":
            return (col, 0, order_hint)
        if kind == "TELEGATE":
            return (col, 2, order_hint)
        return (col, 1, order_hint)

    call_events.sort(key=_key)

    # Track which (col, a, b) tuples are already accounted for by a TELEGATE
    # so we don't ALSO emit a CX for them.
    telegated: set[tuple[int, int, int]] = set()
    for _, _, kind, payload in call_events:
        if kind == "TELEGATE":
            telegated.add((payload["col"], payload["a"], payload["b"]))

    for _, _, kind, payload in call_events:
        if kind == "MIGRATE":
            insts.append(Migrate(q=payload["q"], target=payload["target"]))
            residency[payload["q"]] = payload["target"]
        elif kind == "TELEGATE":
            insts.append(
                Telegate(
                    col=payload["col"],
                    a=payload["a"],
                    b=payload["b"],
                    sp_a=residency[payload["a"]],
                    sp_b=residency[payload["b"]],
                )
            )
        else:
            col, a, b = payload
            if (col, a, b) in telegated:
                continue  # already emitted as TELEGATE
            sp_a = residency[a]
            sp_b = residency[b]
            if sp_a != sp_b:
                raise ResidencyError(
                    f"CX at col {col} on q{a}({sp_a}), q{b}({sp_b}): operands "
                    f"on different species; planner should have inserted a MIGRATE/TELEGATE"
                )
            insts.append(CX(col=col, a=a, b=b, species=sp_a))

    insts.append(Halt())
    initial_residency = {q: plan.assign[q][0] for q in range(n)} if plan.windows else None
    return Program(
        n_qubits=n,
        instructions=insts,
        version="v2",
        objective=plan.objective,
        initial_species=(initial_residency[0] if initial_residency else "T"),
        initial_residency=initial_residency,
    )
