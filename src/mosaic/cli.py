"""CLI — ``mosaic compile / verify / sweep / serve``.

Uses click. All commands read the params directory, load the circuit,
and write into ``--out``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import click

from .circuit import Circuit
from .cost import Weights
from .emitter_v1 import emit_v1
from .isa import Program
from .params import load_params
from .planner_v1 import viterbi
from .qasm_import import import_qasm
from .renderer import render_v1
from .report import render_report_v1
from .runtime import run_ledger
from .segmenter import segment
from .verifier import verify_accounting_v1, verify_equivalence


def _dumps_program(prog: Program) -> str:
    return json.dumps(prog.to_dict(), indent=2, default=str)


def _load_circuit(circuit_path: str | None, qasm_path: str | None) -> Circuit:
    """Load a Circuit from either a JSON path (positional) or a QASM path (--qasm)."""
    if qasm_path and circuit_path:
        raise click.UsageError("provide EITHER a JSON CIRCUIT_PATH OR --qasm PATH, not both")
    if qasm_path:
        return import_qasm(qasm_path)
    if circuit_path:
        return Circuit.from_json(circuit_path)
    raise click.UsageError("provide a JSON CIRCUIT_PATH or --qasm PATH")


@click.group()
def main() -> None:
    """MOSAIC: heterogeneous quantum compiler."""


@main.command()
@click.argument("circuit_path", type=click.Path(exists=True, dir_okay=False), required=False)
@click.option("--qasm", "qasm_path", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Load an OpenQASM 2.0 or 3.0 file instead of a JSON circuit.")
@click.option("--params", "params_dir", default="params", type=click.Path(exists=True, file_okay=False))
@click.option("--objective", default="mixed:30", show_default=True)
@click.option("--out", "out_dir", default="out", type=click.Path(file_okay=False))
@click.option("--verify/--no-verify", default=True, help="Run statevector equivalence check when qubits <= 24.")
def compile(circuit_path: str | None, qasm_path: str | None, params_dir: str, objective: str, out_dir: str, verify: bool) -> None:
    """Compile a circuit with MOSAIC.

    Writes plan.json, program.json, ledger.json, diagram.svg, report.md, verify.txt
    to ``--out``. Circuit source is either a positional JSON path OR ``--qasm PATH``
    (auto-detects OpenQASM 2.0 vs 3.0).
    """
    from .planner_v2 import plan_v2
    from .emitter_v2 import emit_v2
    from .renderer import render_v2

    circuit = _load_circuit(circuit_path, qasm_path)
    params = load_params(params_dir, overrides=circuit.params_override)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    plan = plan_v2(circuit, params, objective=objective)
    program = emit_v2(circuit, plan)
    ledger = run_ledger(program, params)

    (out / "plan.json").write_text(json.dumps(plan.to_dict(), indent=2))
    (out / "program.json").write_text(_dumps_program(program))
    (out / "ledger.json").write_text(json.dumps(ledger.to_dict(), indent=2))
    render_v2(circuit, plan, out / "diagram.svg")
    (out / "report.md").write_text(
        f"# MOSAIC compile report\n\n"
        f"* Objective: **{objective}**\n"
        f"* Qubits: {circuit.n_qubits}  |  Gates: {circuit.n_gates}\n"
        f"* Windows: {len(plan.windows)}\n"
        f"* Migrations: {plan.n_migrations}\n"
        f"* Telegates: {plan.n_telegates}\n"
        f"* EPR pairs: {plan.epr_pairs}\n"
        f"* Cost: {plan.cost:.5g}\n"
        f"* Fidelity units: {plan.fid_units}\n"
        f"* Makespan: {plan.time_ms:.5g} ms\n"
    )
    if verify and circuit.n_qubits <= 24:
        res = verify_equivalence(program, circuit)
        (out / "verify.txt").write_text(
            f"equivalence: {'PASS' if res.ok else 'FAIL'}  ({res.detail})\n"
        )
    else:
        (out / "verify.txt").write_text("skipped\n")

    click.echo(f"[MOSAIC] {objective}  cost={plan.cost:.4g}  epr={plan.epr_pairs}  "
               f"migrations={plan.n_migrations}  telegates={plan.n_telegates}")


@main.command()
@click.argument("program_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--circuit", "circuit_path", required=True, type=click.Path(exists=True, dir_okay=False))
def verify(program_path: str, circuit_path: str) -> None:
    """Run statevector equivalence between program.json and the original circuit."""
    circuit = Circuit.from_json(circuit_path)
    program = Program.from_dict(json.loads(Path(program_path).read_text()))
    res = verify_equivalence(program, circuit)
    click.echo(f"{'PASS' if res.ok else 'FAIL'}: {res.detail}")
    sys.exit(0 if res.ok else 1)


@main.command()
@click.argument("circuit_path", type=click.Path(exists=True, dir_okay=False), required=False)
@click.option("--qasm", "qasm_path", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Load an OpenQASM 2.0 or 3.0 file instead of a JSON circuit.")
@click.option("--params", "params_dir", default="params", type=click.Path(exists=True, file_okay=False))
@click.option("--lambda", "lam_range", default="0.1:1000")
@click.option("--out", "out_path", default="out/lambda_sweep.png", type=click.Path())
def sweep(circuit_path: str | None, qasm_path: str | None, params_dir: str, lam_range: str, out_path: str) -> None:
    """λ sweep transition plot for the mixed objective."""
    from .benchmarks import lambda_sweep

    lo_s, hi_s = lam_range.split(":")
    lo, hi = float(lo_s), float(hi_s)
    lams = [lo, lo * 10, 1.0, 10.0, 30.0, 100.0, hi]
    lams = sorted(set(l for l in lams if lo <= l <= hi))

    circuit = _load_circuit(circuit_path, qasm_path)
    params = load_params(params_dir, overrides=circuit.params_override)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lambda_sweep(circuit, params, lams, out)
    click.echo(f"wrote {out}")


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, type=int, show_default=True)
@click.option("--fixtures", "fixtures_dir", default="fixtures", type=click.Path(exists=True, file_okay=False))
@click.option("--params", "params_dir", default="params", type=click.Path(exists=True, file_okay=False))
@click.option("--open-browser/--no-open-browser", default=True, help="Open the default browser at startup.")
def serve(host: str, port: int, fixtures_dir: str, params_dir: str, open_browser: bool) -> None:
    """Start a local web UI. Opens http://HOST:PORT/ in the default browser."""
    from .web import create_app

    app = create_app(fixtures_dir=fixtures_dir, params_dir=params_dir)
    url = f"http://{host}:{port}/"
    click.echo(f"MOSAIC web UI on {url}  (Ctrl-C to stop)")
    if open_browser:
        import threading
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
