"""Profiler tests: reach / class / interaction graph / idle windows."""
from __future__ import annotations

from mosaic.circuit import Circuit
from mosaic.profiler import profile, reach, is_long
from tests._paths import FIXTURES


def test_reach_and_is_long():
    assert reach((1, 0, 1)) == 1
    assert reach((5, 1, 8)) == 7
    assert not is_long((1, 0, 1))
    assert not is_long((1, 0, 2))  # reach 2 still local
    assert is_long((1, 0, 3))  # reach 3 boundary → long


def test_column_class_normal10_long():
    """Column classes match §7.1 (before segmenter merges them)."""
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    p = profile(c)
    klass = {cp.col: cp.klass for cp in p.columns}
    # From §7.1: cols 1-4 local, col5 long, cols 6-8 local, cols 9-11 long,
    # cols 12-20 local, cols 21-22 long, col 23 local, col 24 long.
    long_cols = {5, 9, 10, 11, 21, 22, 24}
    local_cols = {1, 2, 3, 4, 6, 7, 8, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23}
    for c_i in long_cols:
        assert klass[c_i] == "long", f"col {c_i} should be long"
    for c_i in local_cols:
        assert klass[c_i] == "local", f"col {c_i} should be local"


def test_interaction_graph_simple():
    c = Circuit.from_dict({"n_qubits": 3, "gates": [[1, 0, 1], [2, 1, 2]]})
    p = profile(c)
    assert p.interaction[0] == (1,)
    assert p.interaction[1] == (0, 2)
    assert p.interaction[2] == (1,)


def test_idle_windows():
    c = Circuit.from_dict({"n_qubits": 3, "gates": [[1, 0, 1], [5, 1, 2]]})
    p = profile(c)
    # q0 active at col 1, idle 2..5
    assert p.idle_windows[0] == ((2, 5),)
    # q1 active at cols 1 and 5, idle 2..4
    assert p.idle_windows[1] == ((2, 4),)
    # q2 active at col 5, idle 1..4
    assert p.idle_windows[2] == ((1, 4),)
