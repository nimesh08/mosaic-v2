"""Baseline emitter tests: length invariant."""
from __future__ import annotations

from mosaic.circuit import Circuit
from mosaic.emitter_v1 import emit_v1
from mosaic.isa import CX, Halt, InitH, Switch
from mosaic.params import load_params
from mosaic.planner_v1 import viterbi
from mosaic.segmenter import segment
from tests._paths import FIXTURES, PARAMS_DIR


def test_length_invariant_normal10_long():
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    p = load_params(PARAMS_DIR)
    segs = segment(c)
    plan = viterbi(c, segs, p, objective="mixed:30")
    prog = emit_v1(c, plan)
    n_cx = sum(1 for i in prog.instructions if isinstance(i, CX))
    n_sw = sum(1 for i in prog.instructions if isinstance(i, Switch))
    assert n_cx == c.n_gates
    assert n_sw == plan.n_switches
    assert len(prog.instructions) == 1 + n_cx + n_sw + 1
    assert isinstance(prog.instructions[0], InitH)
    assert isinstance(prog.instructions[-1], Halt)
    assert prog.instructions[0].qubits == tuple(range(c.n_qubits))


def test_roundtrip_program_json():
    """Program.to_dict / from_dict is a lossless roundtrip."""
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    p = load_params(PARAMS_DIR)
    segs = segment(c)
    plan = viterbi(c, segs, p, objective="mixed:30")
    prog = emit_v1(c, plan)
    from mosaic.isa import Program
    prog2 = Program.from_dict(prog.to_dict())
    assert [i.op for i in prog2.instructions] == [i.op for i in prog.instructions]
