"""Flask web UI for MOSAIC.

Multi-page showpiece site.

Pages
-----
* ``GET  /``                              — Playground (compile + 4-way view)
* ``GET  /description``                   — What is MOSAIC + two machines
* ``GET  /spec``                          — Cost model formulas, ISA, params
* ``GET  /architecture``                  — Pipeline diagram + module roles
* ``GET  /benchmarks``                    — Benchmark table across fixtures

API
---
* ``GET  /api/fixtures``                  — bundled circuits + qasm samples
* ``POST /api/compile``                   — runs Original + all-T + all-I + MOSAIC
* ``GET  /api/benchmarks``                — pre-computed matrix
* ``GET  /api/download/<session>/<file>`` — serves a compiled artefact
"""
from __future__ import annotations

import atexit
import json
import shutil
import tempfile
import threading
import traceback
import uuid
from pathlib import Path
from typing import Any

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from ..circuit import Circuit, CircuitError
from ..cost import Weights, segment_fid_cost, segment_time_ms
from ..emitter_v1 import emit_v1
from ..emitter_v2 import emit_v2
from ..params import load_params
from ..planner_v1 import viterbi, PlanV1
from ..planner_v2 import plan_v2 as run_plan_v2
from ..qasm_import import import_qasm, parse_qasm_any
from ..renderer import render_circuit_plain, render_v1, render_v2
from ..report import _forced_plan, render_report_v1
from ..runtime import run_ledger
from ..segmenter import segment, Segment
from ..verifier import verify_accounting_v1, verify_equivalence


# ---------------------------------------------------------------------------


def create_app(
    fixtures_dir: str | Path = "fixtures",
    params_dir: str | Path = "params",
    runs_dir: str | Path | None = None,
) -> Flask:
    fixtures_dir = Path(fixtures_dir).resolve()
    params_dir = Path(params_dir).resolve()
    if runs_dir is None:
        runs_dir = Path(tempfile.mkdtemp(prefix="mosaic_webruns_"))
    else:
        runs_dir = Path(runs_dir).resolve()
        runs_dir.mkdir(parents=True, exist_ok=True)

    def _cleanup():
        try:
            shutil.rmtree(runs_dir, ignore_errors=True)
        except Exception:
            pass

    atexit.register(_cleanup)

    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
    app.config["MOSAIC_FIXTURES_DIR"] = fixtures_dir
    app.config["MOSAIC_PARAMS_DIR"] = params_dir
    app.config["MOSAIC_RUNS_DIR"] = runs_dir
    app.config["MOSAIC_BENCH_CACHE"] = None
    app.config["MOSAIC_BENCH_LOCK"] = threading.Lock()

    _register_routes(app)
    return app


# ---------------------------------------------------------------------------


def _register_routes(app: Flask) -> None:
    fixtures_dir: Path = app.config["MOSAIC_FIXTURES_DIR"]
    params_dir: Path = app.config["MOSAIC_PARAMS_DIR"]
    runs_dir: Path = app.config["MOSAIC_RUNS_DIR"]

    def _load_params_json() -> dict[str, Any]:
        return {
            "transmon": json.loads((params_dir / "transmon.json").read_text()),
            "ion": json.loads((params_dir / "ion.json").read_text()),
            "link": json.loads((params_dir / "link.json").read_text()),
        }

    # ---------------- Pages ----------------

    @app.route("/")
    def index():
        return render_template("index.html", nav_active="playground")

    @app.route("/description")
    def description():
        return render_template(
            "description.html",
            nav_active="description",
            params=_load_params_json(),
        )

    @app.route("/spec")
    def spec():
        return render_template(
            "spec.html",
            nav_active="spec",
            params=_load_params_json(),
        )

    @app.route("/architecture")
    def architecture():
        return render_template("architecture.html", nav_active="architecture")

    @app.route("/benchmarks")
    def benchmarks_page():
        return render_template("benchmarks.html", nav_active="benchmarks")

    # ---------------- API ----------------

    @app.route("/api/fixtures")
    def list_fixtures():
        json_files = sorted(p.name for p in fixtures_dir.glob("*.json"))
        qasm_dir = fixtures_dir / "qasm"
        qasm_files = sorted(p.name for p in qasm_dir.glob("*.qasm")) if qasm_dir.is_dir() else []
        return jsonify({"fixtures": json_files, "qasm": qasm_files})

    @app.route("/api/compile", methods=["POST"])
    def compile_route():
        try:
            circuit, source_desc = _load_circuit_from_request(fixtures_dir)
        except (CircuitError, ValueError) as e:
            return jsonify({"error": f"circuit load failed: {e}"}), 400

        objective = (request.form.get("objective") or "mixed:30").strip()
        try:
            _ = Weights.for_objective(objective)
        except ValueError as e:
            return jsonify({"error": f"objective: {e}"}), 400

        try:
            params = load_params(params_dir, overrides=circuit.params_override)
        except Exception as e:
            return jsonify({"error": f"params load failed: {e}"}), 400

        session_id = uuid.uuid4().hex
        session_dir = runs_dir / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        try:
            payload = _run_fourway(circuit, params, objective, session_dir)
        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": f"pipeline failed: {e}"}), 500

        payload["session_id"] = session_id
        payload["source"] = source_desc
        payload["downloads"] = {
            fname.split(".")[0]: f"/api/download/{session_id}/{fname}"
            for fname in ("plan.json", "program.json", "ledger.json",
                          "diagram.svg", "report.md", "verify.txt", "original.svg")
            if (session_dir / fname).exists()
        }
        return jsonify(payload)

    @app.route("/api/benchmarks")
    def api_benchmarks():
        with app.config["MOSAIC_BENCH_LOCK"]:
            cache = app.config["MOSAIC_BENCH_CACHE"]
            if cache is None:
                cache = _compute_benchmarks(fixtures_dir, params_dir)
                app.config["MOSAIC_BENCH_CACHE"] = cache
        return jsonify(cache)

    @app.route("/api/download/<session_id>/<path:filename>")
    def download(session_id: str, filename: str):
        session_dir = runs_dir / session_id
        if not session_dir.is_dir():
            abort(404)
        target = (session_dir / filename).resolve()
        if not str(target).startswith(str(session_dir.resolve())):
            abort(400)
        if not target.is_file():
            abort(404)
        return send_from_directory(session_dir, filename, as_attachment=True)


# ---------------------------------------------------------------------------


def _load_circuit_from_request(fixtures_dir: Path) -> tuple[Circuit, str]:
    upl = request.files.get("file")
    if upl is not None and upl.filename:
        name = upl.filename
        raw = upl.read().decode("utf-8", errors="replace")
        if name.lower().endswith(".json"):
            return Circuit.from_dict(json.loads(raw), source=name), f"upload:{name}"
        if name.lower().endswith((".qasm", ".qasm3")):
            return parse_qasm_any(raw), f"upload:{name}"
        raise ValueError(f"unsupported upload extension: {name}")

    fixture = (request.form.get("fixture") or "").strip()
    if fixture:
        p = fixtures_dir / fixture
        if not p.is_file():
            raise ValueError(f"fixture not found: {fixture}")
        return Circuit.from_json(p), f"fixture:{fixture}"

    qasm = (request.form.get("qasm") or "").strip()
    if qasm:
        p = fixtures_dir / "qasm" / qasm
        if not p.is_file():
            raise ValueError(f"qasm fixture not found: {qasm}")
        return import_qasm(p), f"qasm:{qasm}"

    raise ValueError("no circuit provided (file, fixture, or qasm)")


# ---------- four-way compile ----------


def _summarize_plan_v1(pl: PlanV1) -> dict[str, Any]:
    return dict(
        fid=pl.fid_units,
        time_ms=pl.time_ms,
        epr=pl.epr_pairs,
        cost=pl.cost,
        switches=pl.n_switches,
    )


def _forced_plan_feasible(
    circuit: Circuit, segs: list[Segment], params, species: str, objective: str
) -> tuple[PlanV1 | None, bool, str | None]:
    """Return (plan, feasible, err). ``all-T``/``all-I`` may be infeasible."""
    if params.species(species).qubits < circuit.n_qubits:
        return None, False, (
            f"infeasible: {species} capacity {params.species(species).qubits} "
            f"< {circuit.n_qubits} qubits"
        )
    try:
        pl = _forced_plan(circuit, segs, params, species, objective)
        return pl, True, None
    except Exception as e:
        return None, False, str(e)


def _run_fourway(circuit: Circuit, params, objective: str, out: Path) -> dict[str, Any]:
    """Produce ORIGINAL + all-transmon + all-ion + MOSAIC plans and full payload."""
    # -- Original circuit SVG --
    original_svg_path = out / "original.svg"
    render_circuit_plain(circuit, original_svg_path)
    original_svg = original_svg_path.read_text()

    segs = segment(circuit)
    plans_out: list[dict[str, Any]] = []

    # -- all-T --
    plT, feasT, errT = _forced_plan_feasible(circuit, segs, params, "T", objective)
    if feasT and plT is not None:
        prog_T = emit_v1(circuit, plT)
        svg_T_path = out / "all_T.svg"
        render_v1(circuit, plT, svg_T_path)
        plans_out.append(dict(
            key="all_T", label="All-transmon",
            svg=svg_T_path.read_text(),
            feasible=True,
            **_summarize_plan_v1(plT),
        ))
    else:
        plans_out.append(dict(key="all_T", label="All-transmon", feasible=False,
                              svg="", cost=float("inf"), fid=0, time_ms=0, epr=0, switches=0,
                              reason=errT))

    # -- all-I --
    plI, feasI, errI = _forced_plan_feasible(circuit, segs, params, "I", objective)
    if feasI and plI is not None:
        prog_I = emit_v1(circuit, plI)
        svg_I_path = out / "all_I.svg"
        render_v1(circuit, plI, svg_I_path)
        plans_out.append(dict(
            key="all_I", label="All-ion",
            svg=svg_I_path.read_text(),
            feasible=True,
            **_summarize_plan_v1(plI),
        ))
    else:
        plans_out.append(dict(key="all_I", label="All-ion", feasible=False,
                              svg="", cost=float("inf"), fid=0, time_ms=0, epr=0, switches=0,
                              reason=errI))

    # -- MOSAIC v2 --
    m_plan = run_plan_v2(circuit, params, objective=objective)
    m_prog = emit_v2(circuit, m_plan)
    m_ledger = run_ledger(m_prog, params)
    m_svg_path = out / "diagram.svg"
    render_v2(circuit, m_plan, m_svg_path)

    # Persist v2 artefacts for downloads
    (out / "plan.json").write_text(json.dumps(m_plan.to_dict(), indent=2))
    (out / "program.json").write_text(json.dumps(m_prog.to_dict(), indent=2))
    (out / "ledger.json").write_text(json.dumps(m_ledger.to_dict(), indent=2))
    report_md = (
        f"# MOSAIC compile report\n\n"
        f"* Objective: **{objective}**\n"
        f"* Qubits: {circuit.n_qubits}  |  Gates: {circuit.n_gates}\n"
        f"* Windows: {len(m_plan.windows)}\n"
        f"* Migrations: {m_plan.n_migrations}\n"
        f"* Telegates: {m_plan.n_telegates}\n"
        f"* EPR pairs: {m_plan.epr_pairs}\n"
        f"* Cost: {m_plan.cost:.5g}\n"
        f"* Fidelity units: {m_plan.fid_units}\n"
        f"* Makespan: {m_plan.time_ms:.5g} ms\n"
    )
    (out / "report.md").write_text(report_md)

    verify_payload = {"ok": True, "detail": "skipped"}
    if circuit.n_qubits <= 24:
        r = verify_equivalence(m_prog, circuit)
        verify_payload = {"ok": bool(r.ok), "detail": r.detail, "fidelity": r.fidelity}
        (out / "verify.txt").write_text(
            f"equivalence: {'PASS' if r.ok else 'FAIL'}  ({r.detail})\n"
        )
    else:
        (out / "verify.txt").write_text("skipped\n")

    plans_out.append(dict(
        key="mosaic", label="MOSAIC",
        svg=m_svg_path.read_text(),
        feasible=True,
        fid=m_plan.fid_units,
        time_ms=m_plan.time_ms,
        epr=m_plan.epr_pairs,
        cost=m_plan.cost,
        n_migrations=m_plan.n_migrations,
        n_telegates=m_plan.n_telegates,
    ))

    # winner argmin cost among feasible
    feasible_plans = [p for p in plans_out if p.get("feasible")]
    winner = min(feasible_plans, key=lambda p: p["cost"])["key"] if feasible_plans else None

    # v2 schedule table
    schedule = []
    for w in m_plan.windows:
        row = dict(win=f"W{w.idx + 1}", cols=f"{w.cols[0]}-{w.cols[1]}",
                   n_gates=len(w.gates), demand=sorted(w.demand))
        for q in range(circuit.n_qubits):
            row[f"q{q}"] = m_plan.assign[q][w.idx]
        schedule.append(row)

    verdict = _verdict_from_plans(winner, m_plan, plans_out)

    return dict(
        objective=objective,
        circuit_summary=dict(
            n_qubits=circuit.n_qubits,
            n_gates=circuit.n_gates,
            n_columns=circuit.n_columns,
        ),
        original_svg=original_svg,
        plans=plans_out,
        winner=winner,
        verdict=verdict,
        verify=verify_payload,
        schedule=schedule,
        report_md=report_md,
        mosaic_summary=dict(
            n_windows=len(m_plan.windows),
            n_migrations=m_plan.n_migrations,
            n_telegates=m_plan.n_telegates,
            epr_pairs=m_plan.epr_pairs,
            cost=m_plan.cost,
            fid_units=m_plan.fid_units,
            time_ms=m_plan.time_ms,
        ),
    )


def _verdict_from_plans(winner: str | None, m_plan, plans_out) -> str:
    if winner is None:
        return "no feasible plan"
    if winner == "mosaic":
        # Compare against the best HOMOGENEOUS
        homos = [p for p in plans_out if p.get("feasible") and p["key"] in ("all_T", "all_I")]
        if homos:
            best_h = min(homos, key=lambda p: p["cost"])
            m_cost = next(p["cost"] for p in plans_out if p["key"] == "mosaic")
            if abs(m_cost - best_h["cost"]) < 1e-9:
                return f"MOSAIC ties with {best_h['label']} (cost {m_cost:.4g})"
            advantage = (best_h["cost"] - m_cost) / max(best_h["cost"], 1e-9) * 100
            return (
                f"MOSAIC wins: {advantage:.1f}% below best homogeneous ({best_h['label']}), "
                f"{m_plan.n_migrations} migration(s), {m_plan.n_telegates} telegate(s)"
            )
        return "MOSAIC is the only feasible plan"
    label = {"all_T": "All-transmon", "all_I": "All-ion"}.get(winner, winner)
    return f"{label} is optimal under this objective"


# ---------- Benchmarks ----------


def _compute_benchmarks(fixtures_dir: Path, params_dir: Path) -> dict[str, Any]:
    fixtures = sorted(fixtures_dir.glob("*.json"))
    objectives = ["fidelity", "time", "mixed:30"]

    rows = []
    for fpath in fixtures:
        try:
            c = Circuit.from_json(fpath)
            params = load_params(params_dir, overrides=c.params_override)
        except Exception as e:
            rows.append(dict(fixture=fpath.name, error=str(e)))
            continue

        segs = segment(c)
        per_objective: dict[str, Any] = {}
        for obj in objectives:
            cell: dict[str, Any] = {}
            plT, feasT, errT = _forced_plan_feasible(c, segs, params, "T", obj)
            cell["all_T"] = dict(
                cost=plT.cost if feasT else None,
                fid=plT.fid_units if feasT else None,
                time_ms=plT.time_ms if feasT else None,
                feasible=feasT,
                reason=errT,
            )
            plI, feasI, errI = _forced_plan_feasible(c, segs, params, "I", obj)
            cell["all_I"] = dict(
                cost=plI.cost if feasI else None,
                fid=plI.fid_units if feasI else None,
                time_ms=plI.time_ms if feasI else None,
                feasible=feasI,
                reason=errI,
            )
            try:
                v2 = run_plan_v2(c, params, objective=obj)
                cell["mosaic"] = dict(
                    cost=v2.cost, fid=v2.fid_units, time_ms=v2.time_ms,
                    epr=v2.epr_pairs, migrations=v2.n_migrations,
                    telegates=v2.n_telegates, feasible=True,
                )
            except Exception as e:
                cell["mosaic"] = dict(feasible=False, reason=str(e))

            # winner
            options = [(k, v.get("cost")) for k, v in cell.items() if v.get("feasible")]
            options = [(k, c) for k, c in options if c is not None]
            cell["winner"] = min(options, key=lambda kc: kc[1])[0] if options else None
            per_objective[obj] = cell

        rows.append(dict(
            fixture=fpath.name,
            n_qubits=c.n_qubits,
            n_gates=c.n_gates,
            objectives=per_objective,
        ))

    # aggregate: strict wins / ties / losses (dominance invariant: losses == 0)
    total = 0
    strict_wins = 0
    ties = 0
    losses = 0
    mosaic_wins = 0  # kept for back-compat (== strict_wins + ties)
    speedups = []
    for r in rows:
        if "objectives" not in r:
            continue
        for obj, cell in r["objectives"].items():
            total += 1
            mosaic_cost = (cell.get("mosaic") or {}).get("cost")
            homo_costs = [
                (cell.get("all_T") or {}).get("cost"),
                (cell.get("all_I") or {}).get("cost"),
            ]
            homo_costs = [c for c in homo_costs if c is not None]
            if cell.get("winner") == "mosaic":
                mosaic_wins += 1
            if mosaic_cost is not None and homo_costs:
                best_h = min(homo_costs)
                # tolerance-aware classification
                tol = 1e-9 * max(1.0, abs(best_h))
                if mosaic_cost < best_h - tol:
                    strict_wins += 1
                elif mosaic_cost <= best_h + tol:
                    ties += 1
                else:
                    losses += 1
                if best_h > 0:
                    speedups.append(best_h / max(mosaic_cost, 1e-12))
            elif mosaic_cost is not None and not homo_costs:
                # both baselines infeasible; MOSAIC wins by default
                strict_wins += 1

    avg_speedup = (sum(speedups) / len(speedups)) if speedups else 0.0
    return dict(
        rows=rows,
        objectives=objectives,
        summary=dict(
            n_cells=total,
            mosaic_wins=mosaic_wins,
            strict_wins=strict_wins,
            ties=ties,
            losses=losses,
            avg_speedup=avg_speedup,
            n_fixtures=sum(1 for r in rows if "objectives" in r),
        ),
    )
