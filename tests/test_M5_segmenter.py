"""Segmenter tests: partition matches the frozen golden."""
from __future__ import annotations

from mosaic.circuit import Circuit
from mosaic.segmenter import segment
from tests._paths import FIXTURES


def test_segmentation_normal10_long():
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    segs = segment(c)
    # §7.1 golden
    expect = [
        ((1, 4), "local", 11),
        ((5, 5), "long", 1),
        ((6, 8), "local", 6),
        ((9, 11), "long", 3),
        ((12, 20), "local", 19),
        ((21, 22), "long", 2),
        ((23, 23), "local", 2),
        ((24, 24), "long", 1),
    ]
    got = [(s.cols, s.klass, s.n_gates) for s in segs]
    assert got == expect, got


def test_empty_circuit_segmentation():
    c = Circuit.from_dict({"n_qubits": 2, "gates": []})
    assert segment(c) == []
