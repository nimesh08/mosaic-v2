"""Params tests: loading & validation."""
from __future__ import annotations

import json
import pytest

from mosaic.params import load_params, ParamsError, with_transmon
from tests._paths import PARAMS_DIR


def test_load_defaults():
    p = load_params(PARAMS_DIR)
    assert p.transmon.name == "transmon"
    assert p.ion.name == "ion"
    assert p.transmon.qubits == 12
    assert p.ion.qubits == 30
    assert p.link.comm_qubits_per_side == 4
    assert p.link.epr_rate_hz == 10_000_000
    assert p.link.link_fidelity == 0.999


def test_override_transmon_qubits():
    p = load_params(PARAMS_DIR, overrides={"transmon": {"qubits": 4}})
    assert p.transmon.qubits == 4
    # untouched fields survive
    assert p.transmon.error_2q == 0.005


def test_missing_dir_raises():
    with pytest.raises(ParamsError):
        load_params("/nonexistent/path")


def test_bad_json_raises(tmp_path):
    (tmp_path / "transmon.json").write_text("{ not json")
    (tmp_path / "ion.json").write_text("{}")
    (tmp_path / "link.json").write_text("{}")
    with pytest.raises(ParamsError):
        load_params(tmp_path)


def test_missing_field_raises(tmp_path):
    (tmp_path / "transmon.json").write_text(json.dumps({"name": "transmon"}))
    (tmp_path / "ion.json").write_text(json.dumps({"name": "ion"}))
    (tmp_path / "link.json").write_text(json.dumps({}))
    with pytest.raises(ParamsError, match="missing fields"):
        load_params(tmp_path)


def test_species_selector():
    p = load_params(PARAMS_DIR)
    assert p.species("T") is p.transmon
    assert p.species("I") is p.ion
    with pytest.raises(ParamsError):
        p.species("X")


def test_with_transmon_helper():
    p = load_params(PARAMS_DIR)
    p2 = with_transmon(p, qubits=4)
    assert p2.transmon.qubits == 4
    assert p.transmon.qubits == 12  # frozen, original untouched
