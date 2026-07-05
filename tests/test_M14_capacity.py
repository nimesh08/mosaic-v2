"""Capacity model tests: per-species limits and residency table."""
from __future__ import annotations

import pytest

from mosaic.capacity import CapacityError, Residency, check_feasibility
from mosaic.params import load_params, with_transmon
from tests._paths import PARAMS_DIR


def test_check_feasibility_ok():
    check_feasibility([0, 1, 2, 3], capacity_T=4)


def test_check_feasibility_raises():
    with pytest.raises(CapacityError, match="capacity 4"):
        check_feasibility([0, 1, 2, 3, 4, 5, 6, 7], capacity_T=4, window_label="w1")


def test_residency_capacity_check():
    p = load_params(PARAMS_DIR, overrides={"transmon": {"qubits": 4}})
    r = Residency(params=p)
    for q in range(4):
        r.set_species(q, "T")
    r.check()  # ok
    r.set_species(4, "T")
    with pytest.raises(CapacityError):
        r.check()


def test_residency_qubits_on_and_free_slots():
    p = load_params(PARAMS_DIR, overrides={"transmon": {"qubits": 4}})
    r = Residency(params=p)
    r.set_species(0, "T"); r.set_species(1, "T"); r.set_species(2, "I")
    assert r.qubits_on("T") == {0, 1}
    assert r.n_on("T") == 2
    assert r.free_slots("T") == 2
