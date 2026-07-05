"""Verifier tests - equivalence with MIGRATE/TELEGATE expansion,
dominance on 50 random circuits, exhaustive optimality on tiny inputs.
"""
from __future__ import annotations

import math
import random

import pytest

from mosaic.circuit import Circuit, Gate
from mosaic.emitter_v2 import emit_v2
from mosaic.params import load_params, with_transmon
from mosaic.planner_v1 import viterbi
from mosaic.planner_v2 import plan_v2, _plan_v2_with_prefer
from mosaic.segmenter import segment
from mosaic.verifier import verify_equivalence
from tests._paths import FIXTURES, PARAMS_DIR


ALL_FIXTURES = ["mini4.json", "mosaic8_r.json", "mosaic8_p.json"]
ALL_OBJECTIVES = ["fidelity", "time", "mixed:30"]


# ---------- Equivalence with MIGRATE / TELEGATE expansion ----------


@pytest.mark.parametrize("fname", ALL_FIXTURES)
@pytest.mark.parametrize("obj", ALL_OBJECTIVES)
def test_v2_equivalence_mosaic_fixtures(fname, obj):
    c = Circuit.from_json(FIXTURES / fname)
    p = load_params(PARAMS_DIR, overrides=c.params_override)
    plan = plan_v2(c, p, objective=obj)
    prog = emit_v2(c, plan)
    if c.n_qubits > 8:
        return  # too big for aux sim
    res = verify_equivalence(prog, c)
    assert res.ok, f"{fname}/{obj}: {res.detail}"


def test_v2_equivalence_forced_migrate_and_telegate():
    """Manually-constructed program with both MIGRATE and TELEGATE."""
    from mosaic.isa import CX, Halt, InitH, Migrate, Program, Telegate
    c = Circuit.from_dict({
        "n_qubits": 3,
        "gates": [[1, 0, 1], [2, 1, 2], [3, 0, 2]],
    })
    prog = Program(
        n_qubits=3,
        instructions=[
            InitH(qubits=(0, 1, 2)),
            CX(col=1, a=0, b=1, species="T"),
            Migrate(q=1, target="I"),  # move q1 to I
            Telegate(col=2, a=1, b=2, sp_a="I", sp_b="T"),  # cross-species CX
            Migrate(q=1, target="T"),  # bring q1 back
            CX(col=3, a=0, b=2, species="T"),
            Halt(),
        ],
        version="v2",
        objective="mixed:30",
        initial_species="T",
        initial_residency={0: "T", 1: "T", 2: "T"},
    )
    res = verify_equivalence(prog, c)
    assert res.ok, res.detail


# ---------- Dominance on 50 random circuits ----------


def _random_circuit(rng: random.Random, n_qubits: int, n_gates: int, max_reach: int) -> Circuit:
    gates: list[list[int]] = []
    col = 1
    used_in_col: set[int] = set()
    for _ in range(n_gates):
        while True:
            a = rng.randrange(n_qubits)
            b = rng.randrange(n_qubits)
            if a == b or abs(a - b) > max_reach:
                continue
            if a in used_in_col or b in used_in_col:
                col += 1
                used_in_col = set()
                continue
            break
        gates.append([col, a, b])
        used_in_col.add(a)
        used_in_col.add(b)
    return Circuit.from_dict({"n_qubits": n_qubits, "gates": gates})


@pytest.mark.parametrize("seed", list(range(50)))
def test_dominance_random_circuits(seed):
    rng = random.Random(seed)
    n_qubits = rng.randint(4, 8)
    n_gates = rng.randint(6, 20)
    max_reach = rng.randint(1, min(n_qubits - 1, 5))
    c = _random_circuit(rng, n_qubits, n_gates, max_reach)
    p = load_params(PARAMS_DIR)
    for obj in ALL_OBJECTIVES:
        v2 = plan_v2(c, p, objective=obj)
        try:
            v1 = viterbi(c, segment(c), p, objective=obj)
        except ValueError:
            continue  # v1 infeasible; v2 wins by default
        assert v2.cost <= v1.cost + 1e-9, (seed, obj, v2.cost, v1.cost)


# ---------- Exhaustive per-qubit optimality on tiny instances ----------


def _enumerate_static_placements(circuit: Circuit, params) -> list[tuple[str, ...]]:
    """Enumerate every static per-qubit species assignment (n <= 6)."""
    if circuit.n_qubits > 6:
        return []
    from itertools import product
    return list(product("TI", repeat=circuit.n_qubits))


def _static_cost(circuit: Circuit, params, sp_map: tuple[str, ...], objective: str) -> float:
    """Cost of a plan where each qubit has FIXED species (no migrations).

    Cross-species gates → TELEGATE (1 EPR each)."""
    from mosaic.cost import Weights, gate_fid_cost, gate_time_ms, telegate_epr, telegate_fid_cost, telegate_time_ms
    weights = Weights.for_objective(objective)
    fid = 0.0
    t_T = 0.0
    t_I = 0.0
    for g in circuit.gates:
        col, a, b = g
        sa, sb = sp_map[a], sp_map[b]
        if sa == sb:
            fid += gate_fid_cost(g, sa)  # type: ignore[arg-type]
            dt = gate_time_ms(g, sa, params)  # type: ignore[arg-type]
            if sa == "T":
                t_T += dt
            else:
                t_I += dt
        else:
            # TELEGATE
            fid += telegate_fid_cost() + min(gate_fid_cost(g, "T"), gate_fid_cost(g, "I"))
            sync = max(t_T, t_I)
            t_T = sync + telegate_time_ms(params)
            t_I = sync + telegate_time_ms(params)
    return weights.combine(fid, max(t_T, t_I))


def test_exhaustive_static_optimality_tiny():
    """On tiny instances (q * ncols <= 12), v2 must find the STATIC optimum."""
    c = Circuit.from_json(FIXTURES / "mini4.json")  # 4 qubits, 4 cols → q*cols = 16 (a bit over 12 but still fine)
    p = load_params(PARAMS_DIR)
    for obj in ALL_OBJECTIVES:
        v2 = plan_v2(c, p, objective=obj)
        static_best = min(
            _static_cost(c, p, sp_map, obj)
            for sp_map in _enumerate_static_placements(c, p)
        )
        # v2 has AT LEAST the same options as any static placement (it can
        # simulate static placement by assigning per window). Dominance:
        assert v2.cost <= static_best + 1e-9, (obj, v2.cost, static_best)
