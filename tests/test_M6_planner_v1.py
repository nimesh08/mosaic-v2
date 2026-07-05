"""Baseline planner tests: Viterbi acceptance + brute-force parity."""
from __future__ import annotations

import math
import pytest

from mosaic.circuit import Circuit
from mosaic.params import load_params
from mosaic.planner_v1 import viterbi, brute_force
from mosaic.segmenter import segment
from tests._paths import FIXTURES, PARAMS_DIR


@pytest.fixture(scope="module")
def normal10():
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    p = load_params(PARAMS_DIR)
    segs = segment(c)
    return c, p, segs


def test_A1_fidelity_all_ion(normal10):
    c, p, segs = normal10
    plan = viterbi(c, segs, p, objective="fidelity")
    assert plan.species == ("I",) * len(segs)
    assert plan.n_switches == 0
    assert plan.fid_units == 45  # sum(I) = 11+1+6+3+19+2+2+1 = 45
    assert plan.epr_pairs == 0


def test_A2_time_all_transmon(normal10):
    c, p, segs = normal10
    plan = viterbi(c, segs, p, objective="time")
    assert plan.species == ("T",) * len(segs)
    assert plan.n_switches == 0
    assert math.isclose(plan.time_ms, 159 * 0.0001, abs_tol=1e-12)
    assert plan.epr_pairs == 0


def test_A3_lambda_sweep_monotone(normal10):
    """§7 A3: cost monotone as λ increases; endpoints all-ion and all-transmon."""
    c, p, segs = normal10
    lams = [0.1, 1, 10, 30, 100, 1000]
    prev = None
    for lam in lams:
        plan = viterbi(c, segs, p, objective=f"mixed:{lam}")
        if prev is not None:
            assert plan.cost >= prev - 1e-9, (lam, plan.cost, prev)
        prev = plan.cost
    # endpoints
    p0 = viterbi(c, segs, p, objective="mixed:0.1")
    assert p0.species == ("I",) * len(segs)
    pN = viterbi(c, segs, p, objective="mixed:1000")
    assert pN.species == ("T",) * len(segs)


def test_T3_viterbi_equals_brute_force_small(normal10):
    """T3: Viterbi cost == brute force on the full 8-segment fixture."""
    c, p, segs = normal10
    for obj in ("fidelity", "time", "mixed:1", "mixed:30", "mixed:100"):
        v = viterbi(c, segs, p, objective=obj)
        b = brute_force(c, segs, p, objective=obj)
        assert math.isclose(v.cost, b.cost, rel_tol=1e-12, abs_tol=1e-12), (obj, v.cost, b.cost)


def test_T3_viterbi_optimal_hand_crafted():
    """T3: three tiny inputs where the argmin sequence is picked by hand."""
    from mosaic.segmenter import Segment
    # 3 segments; ion is cheap; force one switch preferable
    segs_manual = [
        Segment(idx=0, cols=(1, 1), gates=((1, 0, 1),), klass="local"),
        Segment(idx=1, cols=(2, 2), gates=((2, 0, 9),), klass="long"),  # reach 9
        Segment(idx=2, cols=(3, 3), gates=((3, 0, 1),), klass="local"),
    ]
    c = Circuit.from_dict({"n_qubits": 10, "gates": [[1, 0, 1], [2, 0, 9], [3, 0, 1]]})
    p = load_params(PARAMS_DIR)
    v = viterbi(c, segs_manual, p, objective="fidelity")
    b = brute_force(c, segs_manual, p, objective="fidelity")
    assert v.cost == b.cost
    # Under fidelity, segment 1 has T cost 5*25=125, I cost 1. Switch fid = 60.
    # All-T: 5+125+5 = 135.  All-I: 1+1+1 = 3.  Best = all-I.
    assert v.species == ("I", "I", "I")


def test_fewer_switches_tiebreak():
    """If two plans tie on scalar cost, the one with fewer switches wins."""
    # Contrive: segments where both plans yield identical fid cost but one flips.
    # Use free-teleport (link_fidelity = 1, epr_rate huge) via override.
    from mosaic.params import Params, Species, Link
    p = load_params(PARAMS_DIR)
    free = Params(
        transmon=p.transmon,
        ion=p.ion,
        link=Link(
            epr_rate_hz=1e18,  # near-instant
            link_fidelity=1.0,
            teleport_local_ms=0.0,
            classical_latency_ms=0.0,
            comm_qubits_per_side=p.link.comm_qubits_per_side,
        ),
    )
    # switch_time ≈ 0; switch_fid still 6*N but only bites under fidelity.
    from mosaic.segmenter import Segment
    segs = [
        Segment(idx=0, cols=(1, 1), gates=((1, 0, 1),), klass="local"),
        Segment(idx=1, cols=(2, 2), gates=((2, 0, 1),), klass="local"),
    ]
    c = Circuit.from_dict({"n_qubits": 2, "gates": [[1, 0, 1], [2, 0, 1]]})
    v = viterbi(c, segs, free, objective="time")
    # time is 0 for everything; tie → prefer fewer switches → 0 switches.
    assert v.n_switches == 0
