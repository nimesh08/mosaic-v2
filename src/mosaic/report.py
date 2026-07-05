"""Three-way markdown report generator (planner vs all-transmon vs all-ion)."""
from __future__ import annotations

from pathlib import Path

from .circuit import Circuit
from .cost import Weights
from .params import Params
from .planner_v1 import PlanV1, viterbi
from .segmenter import Segment


def _forced_plan(circuit: Circuit, segs: list[Segment], params: Params, forced_sp: str, objective: str) -> PlanV1:
    """A PlanV1 that pins every segment to ``forced_sp`` — for baseline compare."""
    from .cost import segment_fid_cost, segment_time_ms
    fid = sum(segment_fid_cost(s.gates, forced_sp) for s in segs)
    t = sum(segment_time_ms(s.gates, forced_sp, params) for s in segs)
    weights = Weights.for_objective(objective)
    return PlanV1(
        segments=tuple(segs),
        species=tuple([forced_sp] * len(segs)),
        cost=weights.combine(fid, t),
        fid_units=fid,
        time_ms=t,
        n_switches=0,
        epr_pairs=0,
        objective=objective,
        n_qubits=circuit.n_qubits,
    )


def render_report_v1(circuit: Circuit, plan: PlanV1, params: Params, out_path: str | Path) -> Path:
    """Write a markdown report with schedule + three-way comparison."""
    out_path = Path(out_path)
    all_T = _forced_plan(circuit, list(plan.segments), params, "T", plan.objective)
    all_I = _forced_plan(circuit, list(plan.segments), params, "I", plan.objective)

    lines: list[str] = []
    lines.append(f"# MOSAIC compile report (v1)\n")
    lines.append(f"* Objective: **{plan.objective}**")
    lines.append(f"* Qubits: {circuit.n_qubits}  |  Gates: {circuit.n_gates}  |  Segments: {len(plan.segments)}\n")

    lines.append("## Schedule\n")
    lines.append("| # | cols | class | species | n_gates | fid | time_ms |")
    lines.append("|---|---|---|---|---|---|---|")
    from .cost import segment_fid_cost, segment_time_ms
    for i, seg in enumerate(plan.segments):
        sp = plan.species[i]
        fid = segment_fid_cost(seg.gates, sp)
        t = segment_time_ms(seg.gates, sp, params)
        lines.append(
            f"| S{i+1} | {seg.cols[0]}-{seg.cols[1]} | {seg.klass} | {sp} | {seg.n_gates} | {fid} | {t:.5g} |"
        )
    lines.append("")

    lines.append("## Three-way comparison\n")
    lines.append("| plan | fid_units | time_ms | switches | epr_pairs | scalar cost |")
    lines.append("|---|---|---|---|---|---|")
    def _row(label: str, pl: PlanV1) -> str:
        return f"| **{label}** | {pl.fid_units} | {pl.time_ms:.5g} | {pl.n_switches} | {pl.epr_pairs} | {pl.cost:.5g} |"
    lines.append(_row("planner", plan))
    lines.append(_row("all-T (transmon)", all_T))
    lines.append(_row("all-I (ion)", all_I))
    lines.append("")

    # Verdict
    verdict = "MIXED"
    if plan.n_switches == 0 and plan.species and plan.species[0] == "T":
        verdict = "**never switches — plan is all-T**"
    elif plan.n_switches == 0 and plan.species and plan.species[0] == "I":
        verdict = "**never switches — plan is all-I**"
    else:
        verdict = f"plan switches {plan.n_switches}× at cost {plan.n_switches * 60} fid units + {plan.n_switches} × switch_time ms"
    lines.append(f"## Verdict\n{verdict}\n")

    out_path.write_text("\n".join(lines))
    return out_path
