"""Crossover sweep tests."""
from __future__ import annotations

from mosaic.circuit import Circuit
from mosaic.params import load_params
from mosaic.sweep import crossover_sweep, render_heatmap
from tests._paths import FIXTURES, PARAMS_DIR


def test_sweep_produces_heatmap(tmp_path):
    c = Circuit.from_json(FIXTURES / "mosaic8_r.json")
    p = load_params(PARAMS_DIR, overrides=c.params_override)
    result = crossover_sweep(
        c, p,
        objective="mixed:30",
        epr_rates=[1e3, 1e5, 1e7, 1e9],
        link_fids=[0.9, 0.99, 0.999, 0.9999],
    )
    assert result.advantage.shape == (4, 4)
    assert result.plan_class.shape == (4, 4)
    out = tmp_path / "heatmap.png"
    render_heatmap(result, out, title="mosaic8_r sweep")
    assert out.exists()
    assert out.stat().st_size > 500


def test_sweep_advantage_nonnegative_when_v1_feasible():
    """v2 must dominate best homogeneous ⇒ advantage >= 0."""
    c = Circuit.from_json(FIXTURES / "mosaic8_r.json")
    p = load_params(PARAMS_DIR, overrides=c.params_override)
    result = crossover_sweep(
        c, p,
        objective="mixed:30",
        epr_rates=[1e5, 1e7, 1e9],
        link_fids=[0.99, 0.999],
    )
    assert (result.advantage >= -1e-9).all()
