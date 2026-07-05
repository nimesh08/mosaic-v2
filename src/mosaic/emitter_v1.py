"""Baseline emitter.

Lowers a forced-species (all-transmon or all-ion) plan into a linear ISA
program:

    INIT_H(all qubits) → (CX ...)* interleaved with SWITCH at segment
    boundaries where species changes → HALT.

Length invariant: ``len(instructions) == 1 + n_gates + n_switches + 1``.
Used to build the baselines for the three-way comparison.
"""
from __future__ import annotations

from .circuit import Circuit
from .isa import CX, Halt, InitH, Program, Switch
from .planner_v1 import PlanV1


def emit_v1(circuit: Circuit, plan: PlanV1) -> Program:
    insts: list = [InitH(qubits=tuple(range(circuit.n_qubits)))]
    prev_sp = plan.species[0] if plan.species else "T"
    for i, seg in enumerate(plan.segments):
        sp = plan.species[i]
        if i > 0 and sp != prev_sp:
            insts.append(Switch(target=sp, n=circuit.n_qubits))
        for g in seg.gates:
            col, a, b = g
            insts.append(CX(col=col, a=a, b=b, species=sp))
        prev_sp = sp
    insts.append(Halt())

    prog = Program(
        n_qubits=circuit.n_qubits,
        instructions=insts,
        version="v1",
        objective=plan.objective,
        initial_species=plan.species[0] if plan.species else "T",
    )

    # sanity: length invariant
    n_switches = sum(1 for i in insts if isinstance(i, Switch))
    n_cx = sum(1 for i in insts if isinstance(i, CX))
    assert len(insts) == 1 + n_cx + n_switches + 1, (
        len(insts), n_cx, n_switches
    )
    return prog
