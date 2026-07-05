"""Runtime ledger tests: ledger matches planner cost/fid/time/EPR."""
from __future__ import annotations

import math

from mosaic.circuit import Circuit
from mosaic.cost import Weights
from mosaic.emitter_v1 import emit_v1
from mosaic.params import load_params
from mosaic.planner_v1 import viterbi
from mosaic.runtime import run_ledger
from mosaic.segmenter import segment
from tests._paths import FIXTURES, PARAMS_DIR


def test_ledger_matches_planner_all_objectives():
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    p = load_params(PARAMS_DIR)
    segs = segment(c)
    for obj in ("fidelity", "time", "mixed:1", "mixed:30", "mixed:100"):
        plan = viterbi(c, segs, p, objective=obj)
        prog = emit_v1(c, plan)
        ledger = run_ledger(prog, p)
        weights = Weights.for_objective(obj)
        scalar = weights.combine(ledger.fidelity_units, ledger.time_ms)
        assert math.isclose(scalar, plan.cost, abs_tol=1e-9), (obj, scalar, plan.cost)
        assert ledger.epr_pairs == plan.epr_pairs
        assert ledger.n_switches == plan.n_switches
