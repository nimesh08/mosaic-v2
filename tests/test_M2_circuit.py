"""Circuit tests: loading, column iteration, parallelism enforcement."""
from __future__ import annotations

import pytest

from mosaic.circuit import Circuit, CircuitError
from tests._paths import FIXTURES


def test_load_normal10_long():
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    assert c.n_qubits == 10
    assert c.n_gates == 45
    assert c.column_range == (1, 24)
    assert c.n_columns == 24


def test_load_mosaic8_p_with_override():
    c = Circuit.from_json(FIXTURES / "mosaic8_p.json")
    assert c.n_qubits == 8
    assert c.params_override == {"transmon": {"qubits": 4}}


def test_load_mosaic8_r_with_override():
    c = Circuit.from_json(FIXTURES / "mosaic8_r.json")
    assert c.n_qubits == 8
    assert c.params_override == {"transmon": {"qubits": 4}}
    assert c.n_gates == 16


def test_columns_iterator_grouping():
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    cols = list(c.columns())
    # column 1 has 3 gates: [1,0,1],[1,4,5],[1,7,8]
    col_map = dict(cols)
    assert len(col_map[1]) == 3
    assert (1, 0, 1) in col_map[1]
    # column 24 has 1 gate: [24,4,8]
    assert col_map[24] == [(24, 4, 8)]


def test_qubit_reuse_in_column_rejected():
    with pytest.raises(CircuitError, match="reuses qubit"):
        Circuit.from_dict({"n_qubits": 4, "gates": [[1, 0, 1], [1, 1, 2]]})


def test_self_loop_rejected():
    with pytest.raises(CircuitError, match="self-loop"):
        Circuit.from_dict({"n_qubits": 4, "gates": [[1, 0, 0]]})


def test_out_of_range_qubit_rejected():
    with pytest.raises(CircuitError, match="out of range"):
        Circuit.from_dict({"n_qubits": 3, "gates": [[1, 0, 5]]})


def test_reverse_symmetric():
    c = Circuit.from_dict({"n_qubits": 3, "gates": [[1, 0, 1], [3, 1, 2]]})
    r = c.reverse()
    assert r.n_qubits == 3
    # column 3 stays at 1 in reverse (lo->hi flipped)
    assert {g[0] for g in r.gates} == {1, 3}
