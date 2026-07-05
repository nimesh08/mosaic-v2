"""Cost model tests: exact golden costs and error-corrected layer numbers.

These are the hard-frozen numbers the entire plan builds on.
"""
from __future__ import annotations

import math

from mosaic.circuit import Circuit
from mosaic.cost import (
    Weights,
    cx_count_T,
    gate_fid_cost,
    gate_time_ms,
    migrate_time_ms,
    switch_epr,
    switch_fid,
    switch_time_ms,
    telegate_time_ms,
    segment_fid_cost,
    segment_time_ms,
    code_distance,
    phys_per_logical,
    logical_cycle_ms,
)
from mosaic.params import load_params
from tests._paths import FIXTURES, PARAMS_DIR


# --- §7.1 segments hand-recorded here as the golden partition ---
SEG_COLS = [
    (1, 4),
    (5, 5),
    (6, 8),
    (9, 11),
    (12, 20),
    (21, 22),
    (23, 23),
    (24, 24),
]
GOLD_FID_T = [70, 95, 30, 255, 125, 160, 10, 50]
GOLD_FID_I = [11, 1, 6, 3, 19, 2, 2, 1]


def _segments_from_fixture():
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    segs = []
    for lo, hi in SEG_COLS:
        segs.append([g for g in c.gates if lo <= g[0] <= hi])
    return segs


def test_cx_count_T():
    # local: reach 1 → 1
    assert cx_count_T((1, 0, 1)) == 1
    # reach 2 → 4
    assert cx_count_T((3, 0, 2)) == 4
    # reach 7 → 19  (§7.2 S2)
    assert cx_count_T((5, 1, 8)) == 19
    # reach 9 → 25 (§7.2 S4 [9,0,9])
    assert cx_count_T((9, 0, 9)) == 25


def test_golden_transmon_fid_per_segment():
    segs = _segments_from_fixture()
    got = [segment_fid_cost(s, "T") for s in segs]
    assert got == GOLD_FID_T, f"expected {GOLD_FID_T} got {got}"


def test_golden_ion_fid_per_segment():
    segs = _segments_from_fixture()
    got = [segment_fid_cost(s, "I") for s in segs]
    assert got == GOLD_FID_I, f"expected {GOLD_FID_I} got {got}"


def test_decision_arithmetic_absorb_S2():
    """§7.2: absorb S2 into a run of T ⇔ 95 < 2*60 + 1 = 121.

    Round-trip to I costs two switches (2*switch_fid(10)=2*60=120) plus 1 fid
    for the single ion gate = 121; staying on T pays 95. So the planner keeps
    S2 on transmon.
    """
    assert switch_fid(10) == 60
    assert GOLD_FID_T[1] == 95
    assert GOLD_FID_I[1] == 1
    stay_T = GOLD_FID_T[1]
    round_trip = 2 * switch_fid(10) + GOLD_FID_I[1]
    assert stay_T < round_trip, (stay_T, round_trip)


def test_decision_arithmetic_roundtrip_S4():
    """§7.2: round-trip to I for S4 ⇔ 2*60 + 3 = 123 < 255."""
    round_trip = 2 * switch_fid(10) + GOLD_FID_I[3]
    stay_T = GOLD_FID_T[3]
    assert round_trip < stay_T, (round_trip, stay_T)


def test_decision_arithmetic_oneway_tail_S6_S8():
    """§7.2: one-way T→I from S6 onwards ⇔ 60 + (2+2+1) = 65 < 160+10+50 = 220."""
    stay_T = GOLD_FID_T[5] + GOLD_FID_T[6] + GOLD_FID_T[7]
    switch_then_I = switch_fid(10) + GOLD_FID_I[5] + GOLD_FID_I[6] + GOLD_FID_I[7]
    assert stay_T == 220
    assert switch_then_I == 65
    assert switch_then_I < stay_T


def test_switch_time_10_qubits():
    """§7.4 formula: ceil(10/4)*0.4 + 10/1e7*1000 + 0.001.

    ceil(10/4)=3 -> 1.2 + 0.001 + 0.001 = 1.202 ms.  (Spec text quotes 1.201;
    the formula it derives evaluates to 1.202 — we pin the formula.)
    """
    p = load_params(PARAMS_DIR)
    t = switch_time_ms(10, p)
    assert math.isclose(t, 1.202, abs_tol=1e-9)
    assert switch_epr(10) == 10


def test_switch_time_zero():
    p = load_params(PARAMS_DIR)
    assert switch_time_ms(0, p) == 0.0


def test_migrate_and_telegate_time():
    p = load_params(PARAMS_DIR)
    assert math.isclose(migrate_time_ms(p), 0.401, abs_tol=1e-9)  # 0.4 + 0.001
    assert math.isclose(telegate_time_ms(p), 0.401, abs_tol=1e-9)


def test_all_transmon_time_A2():
    """§7 A2 acceptance: total time on all-T = 159 * 0.0001 ≈ 0.0159 ms.

    159 = sum of cx_count_T over ALL 45 gates.
    """
    p = load_params(PARAMS_DIR)
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    total_cx = sum(cx_count_T(g) for g in c.gates)
    assert total_cx == 159, total_cx
    t = segment_time_ms(list(c.gates), "T", p)
    assert math.isclose(t, 159 * 0.0001, abs_tol=1e-12)


# ---------- Objective scalarizers ----------

def test_weights_parsing():
    assert Weights.for_objective("fidelity") == Weights(1.0, 0.0)
    assert Weights.for_objective("time") == Weights(0.0, 1.0)
    assert Weights.for_objective("mixed") == Weights(1.0, 30.0)
    assert Weights.for_objective("mixed:30") == Weights(1.0, 30.0)
    w = Weights.for_objective("mixed:0.1")
    assert w.fid == 1.0 and w.time == 0.1


# ---------- Error-corrected layer goldens ----------

def test_qec_transmon_d33():
    p = load_params(PARAMS_DIR)
    d = code_distance(p.transmon)
    assert d == 33
    assert phys_per_logical(p.transmon) == 2 * 33 * 33  # 2178
    assert math.isclose(logical_cycle_ms(p.transmon), 33 * 0.001, abs_tol=1e-12)


def test_qec_ion_d9():
    p = load_params(PARAMS_DIR)
    d = code_distance(p.ion)
    assert d == 9
    assert phys_per_logical(p.ion) == 2 * 9 * 9  # 162
    assert math.isclose(logical_cycle_ms(p.ion), 9 * 0.4, abs_tol=1e-12)
