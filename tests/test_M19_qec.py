"""Error-corrected layer tests.

Frozen goldens (transmon d=33/2178/0.033, ion d=9/162/3.6) are covered in
``test_M4_costs.py``. Here we also exercise the ``logical-spacetime`` objective.
"""
from __future__ import annotations

import math

from mosaic.circuit import Circuit
from mosaic.cost import Weights, code_distance, logical_cycle_ms, phys_per_logical
from mosaic.params import load_params
from mosaic.planner_v2 import plan_v2
from tests._paths import FIXTURES, PARAMS_DIR


def test_qec_transmon_d33_pinned():
    p = load_params(PARAMS_DIR)
    assert code_distance(p.transmon) == 33
    assert phys_per_logical(p.transmon) == 2178
    assert math.isclose(logical_cycle_ms(p.transmon), 0.033, abs_tol=1e-9)


def test_qec_ion_d9_pinned():
    p = load_params(PARAMS_DIR)
    assert code_distance(p.ion) == 9
    assert phys_per_logical(p.ion) == 162
    assert math.isclose(logical_cycle_ms(p.ion), 3.6, abs_tol=1e-9)


def test_logical_spacetime_objective_plan_v2():
    """logical-spacetime objective returns a finite cost and picks a plan."""
    c = Circuit.from_json(FIXTURES / "mosaic8_r.json")
    p = load_params(PARAMS_DIR, overrides=c.params_override)
    plan = plan_v2(c, p, objective="logical-spacetime")
    assert plan.cost >= 0
    # We shouldn't blow up on this objective; sanity check on epr and plan.
    assert plan.epr_pairs >= 0


def test_weights_logical_spacetime():
    w = Weights.for_objective("logical-spacetime")
    assert w.logical_spacetime == 1.0
    assert w.fid == 0.0 and w.time == 0.0
