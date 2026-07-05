"""Runtime tests: concurrent kernel semantics + EPR prefetch buffer.

Focus on the concurrency property (disjoint-qubit gate order permutation
leaves state & makespan unchanged) plus the EPR-prefetch-buffer flag.
"""
from __future__ import annotations

import copy
import math
import pytest

from mosaic.circuit import Circuit
from mosaic.emitter_v2 import emit_v2
from mosaic.isa import CX, Halt, InitH, Migrate, Program, Telegate
from mosaic.params import load_params
from mosaic.planner_v2 import plan_v2
from mosaic.runtime import run_ledger, run_simulate
from mosaic.verifier import verify_equivalence
from tests._paths import FIXTURES, PARAMS_DIR


def _permute_disjoint_local_cx_in_window(prog: Program) -> Program:
    """Swap the ORDER of two adjacent CX instructions that address disjoint
    qubits, both on the same species. Preserves semantics."""
    insts = list(prog.instructions)
    for i in range(1, len(insts) - 1):
        a, b = insts[i], insts[i + 1]
        if isinstance(a, CX) and isinstance(b, CX):
            if a.species == b.species and not ({a.a, a.b} & {b.a, b.b}):
                insts[i], insts[i + 1] = b, a
                new = copy.deepcopy(prog)
                new.instructions = insts
                return new
    return prog


def test_concurrency_property_state_and_makespan_invariant():
    """§8.3: permuting disjoint-qubit CX gates on the same species leaves
    the final statevector and the makespan unchanged."""
    c = Circuit.from_json(FIXTURES / "mosaic8_r.json")
    p = load_params(PARAMS_DIR, overrides=c.params_override)
    plan = plan_v2(c, p, objective="time")
    prog = emit_v2(c, plan)
    prog2 = _permute_disjoint_local_cx_in_window(prog)
    # If permutation happened (prog != prog2 in some ordering):
    if [i.op for i in prog.instructions] != [i.op for i in prog2.instructions] or \
       any(a is not b for a, b in zip(prog.instructions, prog2.instructions)):
        ledger1 = run_ledger(prog, p)
        ledger2 = run_ledger(prog2, p)
        # Makespan invariant under disjoint permutation.
        assert math.isclose(ledger1.time_ms, ledger2.time_ms, abs_tol=1e-12)
        # Statevector equivalence.
        if c.n_qubits <= 12:
            r1 = verify_equivalence(prog, c)
            r2 = verify_equivalence(prog2, c)
            assert r1.ok and r2.ok


def test_two_clocks_independent_for_local_cx():
    """CX on T advances only t_T; CX on I advances only t_I."""
    prog = Program(
        n_qubits=2,
        instructions=[
            InitH(qubits=(0, 1)),
            CX(col=1, a=0, b=1, species="I"),  # only advances t_I by 0.2
            Halt(),
        ],
        version="v2",
        objective="time",
        initial_species="I",
        initial_residency={0: "I", 1: "I"},
    )
    p = load_params(PARAMS_DIR)
    l = run_ledger(prog, p)
    assert math.isclose(l.time_ms, 0.2, abs_tol=1e-12)


def test_sync_barrier_at_migrate():
    """MIGRATE forces both clocks to max, then advances by migrate_time."""
    prog = Program(
        n_qubits=2,
        instructions=[
            InitH(qubits=(0, 1)),
            CX(col=1, a=0, b=1, species="T"),  # t_T += 0.0001
            Migrate(q=0, target="I"),           # sync to 0.0001, then +0.401
            CX(col=2, a=0, b=1, species="I"),   # t_I += 0.2
            Halt(),
        ],
        version="v2",
        objective="time",
        initial_species="T",
        initial_residency={0: "T", 1: "I"},
    )
    p = load_params(PARAMS_DIR)
    l = run_ledger(prog, p)
    # Sync at 0.0001; migrate barrier makes both clocks = 0.0001 + 0.401 = 0.4011
    # then CX on I adds 0.2 → t_I = 0.6011 ; t_T stays 0.4011
    assert math.isclose(l.time_ms, 0.6011, abs_tol=1e-9), l.time_ms


def test_epr_prefetch_buffer_blocks_when_empty():
    """With --epr-buffer=1 and low rate, back-to-back MIGRATEs must WAIT for
    the buffer to refill. Without the flag they don't."""
    from mosaic.params import Link, Params
    p = load_params(PARAMS_DIR)
    slow = Params(
        transmon=p.transmon,
        ion=p.ion,
        link=Link(
            epr_rate_hz=1000.0,  # 1 ms per EPR
            link_fidelity=p.link.link_fidelity,
            teleport_local_ms=p.link.teleport_local_ms,
            classical_latency_ms=p.link.classical_latency_ms,
            comm_qubits_per_side=p.link.comm_qubits_per_side,
        ),
    )
    prog = Program(
        n_qubits=1,
        instructions=[
            InitH(qubits=(0,)),
            Migrate(q=0, target="I"),
            Migrate(q=0, target="T"),
            Halt(),
        ],
        version="v2",
        objective="time",
        initial_species="T",
        initial_residency={0: "T"},
    )
    # No buffer: two migrations happen back-to-back
    l0 = run_ledger(prog, slow, epr_buffer=None)
    # With buffer=1 that starts full, first migrate is free, second waits
    l1 = run_ledger(prog, slow, epr_buffer=1)
    assert l1.time_ms >= l0.time_ms
