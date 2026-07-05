"""Partitioner tests: windows + Belady eviction against the frozen checkerboard.

Golden for mosaic8_p (transmon.qubits=4):
* windows [1-4], [6-9], [11-13]
* boundary 1 evicts {0,1,2,3} (next use col 11, farthest)
* boundary 2 evicts {4,5,6,7}
* handoffs: [5,3,4] and [10,7,0] become TELEGATEs
* q0-q3 species = [T, I, T];  q4-q7 species = [I, T, I]
* 8 MIGRATE per boundary x 2 = 16, + 2 handoff-TELEGATEs = 18 EPR
"""
from __future__ import annotations

from mosaic.circuit import Circuit
from mosaic.params import load_params
from mosaic.partitioner import partition
from tests._paths import FIXTURES, PARAMS_DIR


def test_mosaic8_p_windows():
    c = Circuit.from_json(FIXTURES / "mosaic8_p.json")
    p = load_params(PARAMS_DIR, overrides=c.params_override)
    assert p.transmon.qubits == 4
    res = partition(c, p)
    wins = res.windows
    assert [w.cols for w in wins] == [(1, 4), (6, 9), (11, 13)], [w.cols for w in wins]
    assert [w.demand for w in wins] == [
        frozenset({0, 1, 2, 3}),
        frozenset({4, 5, 6, 7}),
        frozenset({0, 1, 2, 3}),
    ]


def test_mosaic8_p_handoffs():
    c = Circuit.from_json(FIXTURES / "mosaic8_p.json")
    p = load_params(PARAMS_DIR, overrides=c.params_override)
    res = partition(c, p)
    handoff_gates = res.handoffs
    assert (5, 3, 4) in handoff_gates
    assert (10, 7, 0) in handoff_gates
    assert len(handoff_gates) == 2


def test_mosaic8_p_checkerboard_species():
    c = Circuit.from_json(FIXTURES / "mosaic8_p.json")
    p = load_params(PARAMS_DIR, overrides=c.params_override)
    res = partition(c, p)
    # Per-window residencies for q0-q3 and q4-q7
    resid = res.residency_per_window
    assert [resid[w].assignment[q] for w in range(3) for q in range(4)] == [
        # W1: q0-q3 on T
        "T", "T", "T", "T",
        # W2: q0-q3 evicted to I
        "I", "I", "I", "I",
        # W3: q0-q3 back on T
        "T", "T", "T", "T",
    ]
    assert [resid[w].assignment[q] for w in range(3) for q in range(4, 8)] == [
        # W1: q4-q7 on I
        "I", "I", "I", "I",
        # W2: q4-q7 on T
        "T", "T", "T", "T",
        # W3: q4-q7 back on I
        "I", "I", "I", "I",
    ]


def test_mosaic8_p_migrate_count_and_epr_total():
    c = Circuit.from_json(FIXTURES / "mosaic8_p.json")
    p = load_params(PARAMS_DIR, overrides=c.params_override)
    res = partition(c, p)
    # 8 MIGRATE per boundary × 2 = 16
    assert len(res.migrate_calls) == 16
    # Plus the 2 handoff TELEGATEs → 18 EPR total (each contributes 1 EPR)
    total_epr = len(res.migrate_calls) + len(res.handoffs)
    assert total_epr == 18
