"""Renderer / CLI / benchmarks tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from mosaic.circuit import Circuit
from mosaic.cli import main as cli_main
from mosaic.params import load_params
from mosaic.planner_v1 import viterbi
from mosaic.renderer import render_v1
from mosaic.report import render_report_v1
from mosaic.segmenter import segment
from tests._paths import FIXTURES, PARAMS_DIR


def test_render_v1_writes_svg(tmp_path):
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    p = load_params(PARAMS_DIR)
    plan = viterbi(c, segment(c), p, objective="mixed:30")
    out = tmp_path / "diagram.svg"
    render_v1(c, plan, out)
    assert out.exists()
    assert out.stat().st_size > 500
    text = out.read_text()
    assert "<svg" in text


def test_report_v1_writes_md(tmp_path):
    c = Circuit.from_json(FIXTURES / "normal10_long.json")
    p = load_params(PARAMS_DIR)
    plan = viterbi(c, segment(c), p, objective="mixed:30")
    out = tmp_path / "report.md"
    render_report_v1(c, plan, p, out)
    text = out.read_text()
    assert "Three-way comparison" in text
    assert "all-T" in text and "all-I" in text
    assert "planner" in text


def test_cli_compile_end_to_end(tmp_path):
    """v1 demo (spec §10 step 1): compile → 6 outputs; tests use CliRunner."""
    workdir = tmp_path / "work"
    shutil.copytree(FIXTURES, workdir / "fixtures")
    shutil.copytree(PARAMS_DIR, workdir / "params")

    runner = CliRunner()
    result = runner.invoke(
        cli_main,
        [
            "compile",
            str(workdir / "fixtures" / "normal10_long.json"),
            "--params", str(workdir / "params"),
            "--objective", "mixed:30",
            "--out", str(workdir / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    out = workdir / "out"
    for fname in ("plan.json", "program.json", "ledger.json", "diagram.svg", "report.md", "verify.txt"):
        assert (out / fname).exists(), fname

    ver = (out / "verify.txt").read_text()
    assert "PASS" in ver


def test_cli_link_edit_kills_switches(tmp_path):
    """Reduce epr_rate: teleport becomes expensive under `time` -> MOSAIC stops
    migrating (0 migrations, 0 telegates, EPR = 0)."""
    workdir = tmp_path / "work"
    shutil.copytree(FIXTURES, workdir / "fixtures")
    shutil.copytree(PARAMS_DIR, workdir / "params")
    link_path = workdir / "params" / "link.json"
    link = json.loads(link_path.read_text())
    link["epr_rate_hz"] = 1e3  # 10^7 -> 10^3
    link_path.write_text(json.dumps(link))

    runner = CliRunner()
    result = runner.invoke(
        cli_main,
        [
            "compile",
            str(workdir / "fixtures" / "normal10_long.json"),
            "--params", str(workdir / "params"),
            "--objective", "time",
            "--out", str(workdir / "out"),
        ],
    )
    assert result.exit_code == 0, result.output
    plan = json.loads((workdir / "out" / "plan.json").read_text())
    # With expensive teleport, MOSAIC should refuse to move anything.
    assert plan["n_migrations"] == 0
    assert plan["n_telegates"] == 0
    assert plan["epr_pairs"] == 0


def test_cli_sweep(tmp_path):
    workdir = tmp_path / "work"
    shutil.copytree(FIXTURES, workdir / "fixtures")
    shutil.copytree(PARAMS_DIR, workdir / "params")

    runner = CliRunner()
    result = runner.invoke(
        cli_main,
        [
            "sweep",
            str(workdir / "fixtures" / "normal10_long.json"),
            "--params", str(workdir / "params"),
            "--lambda", "0.1:1000",
            "--out", str(workdir / "sweep.png"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert (workdir / "sweep.png").exists()


def test_benchmarks_csv(tmp_path):
    from mosaic.benchmarks import bench_folder
    p = load_params(PARAMS_DIR)
    csv_path = tmp_path / "bench.csv"
    bench_folder(FIXTURES, p, csv_path)
    assert csv_path.exists()
    text = csv_path.read_text()
    assert "fixture,objective,n_qubits" in text
    # At least one 'never switch' verdict — n_switches column should have a 0.
    assert ",0," in text or ",0\n" in text
