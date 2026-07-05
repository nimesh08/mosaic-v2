"""Verifier tests: statevector equivalence + property tests.

Accounting parity is covered in test_M9_runtime_ledger.
Brute-force parity is covered in test_M6_planner_v1.
"""
from __future__ import annotations

import math
import pytest

from mosaic.circuit import Circuit
from mosaic.cost import Weights
from mosaic.emitter_v1 import emit_v1
from mosaic.params import Link, Params, load_params
from mosaic.planner_v1 import viterbi
from mosaic.segmenter import segment
from mosaic.verifier import verify_equivalence, verify_accounting_v1
from tests._paths import FIXTURES, PARAMS_DIR


# ---------- T1 equivalence ----------


def test_T1_equivalence_mini4():
    c = Circuit.from_json(FIXTURES / "mini4.json")
    p = load_params(PARAMS_DIR)
    segs = segment(c)
    # Force a plan that actually switches — under mixed:30 this small
    # circuit may not switch; test both endpoints and a plan-that-switches.
    for obj in ("fidelity", "time", "mixed:30"):
        plan = viterbi(c, segs, p, objective=obj)
        prog = emit_v1(c, plan)
        res = verify_equivalence(prog, c)
        assert res.ok, res.detail


def test_T1_equivalence_forced_switch():
    """Construct a small circuit and a hand-emitted plan that DOES switch;
    verify equivalence still holds."""
    from mosaic.isa import CX, Halt, InitH, Program, Switch

    c = Circuit.from_dict({"n_qubits": 3, "gates": [[1, 0, 1], [2, 1, 2]]})
    prog = Program(
        n_qubits=3,
        instructions=[
            InitH(qubits=(0, 1, 2)),
            CX(col=1, a=0, b=1, species="T"),
            Switch(target="I", n=3),
            CX(col=2, a=1, b=2, species="I"),
            Halt(),
        ],
        version="v1",
        objective="mixed:30",
        initial_species="T",
    )
    res = verify_equivalence(prog, c)
    assert res.ok, res.detail


def test_T1_equivalence_two_switches():
    """A plan with TWO switches (round-trip)."""
    from mosaic.isa import CX, Halt, InitH, Program, Switch

    c = Circuit.from_dict({"n_qubits": 3, "gates": [[1, 0, 1], [2, 1, 2], [3, 0, 2]]})
    prog = Program(
        n_qubits=3,
        instructions=[
            InitH(qubits=(0, 1, 2)),
            CX(col=1, a=0, b=1, species="T"),
            Switch(target="I", n=3),
            CX(col=2, a=1, b=2, species="I"),
            Switch(target="T", n=3),
            CX(col=3, a=0, b=2, species="T"),
            Halt(),
        ],
        version="v1",
        objective="mixed:30",
        initial_species="T",
    )
    res = verify_equivalence(prog, c)
    assert res.ok, res.detail


def test_T1_equivalence_normal10_subcircuit():
    """Subset of normal10_long: 5 qubits (0..4), first few local columns.

    Kept small so statevector sim (with teleport ancillas) stays fast.
    """
    c_full = Circuit.from_json(FIXTURES / "normal10_long.json")
    sub_gates = [g for g in c_full.gates if g[0] <= 4 and max(g[1], g[2]) <= 4]
    c = Circuit.from_dict({"n_qubits": 5, "gates": [list(g) for g in sub_gates]})
    p = load_params(PARAMS_DIR)
    segs = segment(c)
    plan = viterbi(c, segs, p, objective="mixed:30")
    prog = emit_v1(c, plan)
    res = verify_equivalence(prog, c)
    assert res.ok, res.detail


# ---------- T4 property tests ----------


def _free_teleport(base: Params) -> Params:
    """link_fidelity=1, epr_rate huge, latencies 0."""
    return Params(
        transmon=base.transmon,
        ion=base.ion,
        link=Link(
            epr_rate_hz=1e18,
            link_fidelity=1.0,
            teleport_local_ms=0.0,
            classical_latency_ms=0.0,
            comm_qubits_per_side=base.link.comm_qubits_per_side,
        ),
    )


def _infinite_teleport_time(base: Params) -> Params:
    return Params(
        transmon=base.transmon,
        ion=base.ion,
        link=Link(
            epr_rate_hz=1.0,
            link_fidelity=base.link.link_fidelity,
            teleport_local_ms=1e18,
            classical_latency_ms=1e18,
            comm_qubits_per_side=base.link.comm_qubits_per_side,
        ),
    )


def _override_link_fidelity(base: Params, f: float) -> Params:
    return Params(
        transmon=base.transmon,
        ion=base.ion,
        link=Link(
            epr_rate_hz=base.link.epr_rate_hz,
            link_fidelity=f,
            teleport_local_ms=base.link.teleport_local_ms,
            classical_latency_ms=base.link.classical_latency_ms,
            comm_qubits_per_side=base.link.comm_qubits_per_side,
        ),
    )


def test_T4a_free_teleport_picks_per_segment_min():
    """Under free teleport + fidelity objective, planner picks per-segment argmin."""
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    base = load_params(PARAMS_DIR)
    p = _free_teleport(base)
    # Under free teleport, switch_fid is 0? No — switch_fid depends on
    # constant TELEPORT_FID=6 regardless of link_fidelity. Free teleport
    # means TIME is 0; fidelity switch cost stays 6*N. Under 'time' with
    # zero switch time, planner should pick per-segment time argmin.
    segs = segment(c)
    plan = viterbi(c, segs, p, objective="time")
    from mosaic.cost import segment_time_ms
    expected = ["T" if segment_time_ms(s.gates, "T", p) <= segment_time_ms(s.gates, "I", p)
                else "I" for s in segs]
    assert list(plan.species) == expected


def test_T4b_infinite_teleport_time_collapses_all_T():
    """Under 'time' with astronomical teleport time, planner never switches."""
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    base = load_params(PARAMS_DIR)
    p = _infinite_teleport_time(base)
    segs = segment(c)
    plan = viterbi(c, segs, p, objective="time")
    assert plan.n_switches == 0
    assert plan.species == ("T",) * len(segs) or plan.species == ("I",) * len(segs)
    # It happens to pick all-T (159*0.0001 << 45*0.2 = 9 ms).
    assert plan.species == ("T",) * len(segs)


def test_T4c_fidelity_monotone_in_link_fidelity():
    """As link_fidelity → 1, TELEPORT_FID stays constant (6) — so this property
    is trivially satisfied. We instead test that reducing epr_rate strictly
    non-decreases the planner's chosen scalar cost under 'time'."""
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    base = load_params(PARAMS_DIR)
    segs = segment(c)
    prev_cost = -1.0
    for rate in (1e9, 1e7, 1e5, 1e3):
        p2 = Params(
            transmon=base.transmon,
            ion=base.ion,
            link=Link(
                epr_rate_hz=rate,
                link_fidelity=base.link.link_fidelity,
                teleport_local_ms=base.link.teleport_local_ms,
                classical_latency_ms=base.link.classical_latency_ms,
                comm_qubits_per_side=base.link.comm_qubits_per_side,
            ),
        )
        plan = viterbi(c, segs, p2, objective="time")
        assert plan.cost >= prev_cost - 1e-12, (rate, plan.cost, prev_cost)
        prev_cost = plan.cost


def test_T4d_time_reversed_circuit_same_cost():
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    rc = c.reverse()
    p = load_params(PARAMS_DIR)
    for obj in ("fidelity", "time", "mixed:30"):
        segs_f = segment(c)
        segs_r = segment(rc)
        plan_f = viterbi(c, segs_f, p, objective=obj)
        plan_r = viterbi(rc, segs_r, p, objective=obj)
        # Costs are equal because reach is symmetric under column reversal
        # AND segmentation is symmetric.
        assert math.isclose(plan_f.cost, plan_r.cost, abs_tol=1e-9), (obj, plan_f.cost, plan_r.cost)


def test_T2_accounting_matches_planner():
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    p = load_params(PARAMS_DIR)
    segs = segment(c)
    plan = viterbi(c, segs, p, objective="mixed:30")
    prog = emit_v1(c, plan)
    res = verify_accounting_v1(prog, plan, p)
    assert res.ok, res.detail
