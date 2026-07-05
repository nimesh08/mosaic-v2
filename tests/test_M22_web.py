"""Web UI tests: multi-page Flask app."""
from __future__ import annotations

import io
import json

import pytest

from mosaic.web import create_app
from tests._paths import FIXTURES, PARAMS_DIR


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    runs = tmp_path_factory.mktemp("webruns")
    return create_app(fixtures_dir=FIXTURES, params_dir=PARAMS_DIR, runs_dir=runs)


@pytest.fixture()
def client(app):
    return app.test_client()


# ---------- Pages ----------


def test_index_serves_html(client):
    r = client.get("/")
    assert r.status_code == 200
    html = r.data.decode()
    assert "<html" in html.lower()
    assert "MOSAIC" in html
    # Nav present
    for label in ("Playground", "Description", "Spec", "Architecture", "Benchmarks"):
        assert label in html


def test_description_page(client):
    r = client.get("/description")
    assert r.status_code == 200
    html = r.data.decode()
    assert "MOSAIC" in html
    assert "transmon" in html.lower()
    assert "ion" in html.lower()


def test_spec_page(client):
    r = client.get("/spec")
    assert r.status_code == 200
    html = r.data.decode()
    assert "cx_count_T" in html or "cx_count" in html
    assert "switch_time" in html
    assert "teleport" in html.lower()


def test_architecture_page(client):
    r = client.get("/architecture")
    assert r.status_code == 200
    html = r.data.decode()
    assert "planner" in html.lower()
    assert "verifier" in html.lower()
    # Two-clock runtime section
    assert "sync" in html.lower()


def test_architecture_page_has_all_stage_sections(client):
    """The deep pipeline walkthrough exposes eight stages, each with an
    'Assumptions' section and 'Why this approach' paragraph."""
    r = client.get("/architecture")
    assert r.status_code == 200
    html = r.data.decode()
    # Each stage anchor id must be present.
    for anchor in (
        "stage-loader",
        "stage-profiler",
        "stage-cost",
        "stage-partitioner",
        "stage-planner",
        "stage-emitter",
        "stage-runtime",
        "stage-verifier",
    ):
        assert f'id="{anchor}"' in html, f"missing section anchor: {anchor}"
    # The four subsection headings appear >= 8 times (once per stage).
    assert html.count("What it does") >= 8
    assert html.count("How it does it") >= 8
    assert html.count("Assumptions") >= 8
    assert html.count("Why this approach") >= 8
    # Prism-python code fences present (Loader, Profiler, ... snippets).
    assert html.count('language-python') >= 8


def test_architecture_worked_trace_mosaic8r(client):
    """The mosaic8_r under `time` gate-by-gate worked trace is inline."""
    r = client.get("/architecture")
    html = r.data.decode()
    assert "mosaic8_r" in html
    assert "1.802" in html                # makespan
    assert "MIGRATE q4" in html            # first migration in the trace
    assert "MIGRATE q3" in html            # second migration in the trace
    assert "worked-trace" in html          # css class present


def test_spec_references_section(client):
    """The References section is rendered with all 7 anchor ids."""
    r = client.get("/spec")
    assert r.status_code == 200
    html = r.data.decode()
    assert "References" in html
    for anchor in (
        "ref-bbcjpw",
        "ref-gottesman-chuang",
        "ref-fowler",
        "ref-belady",
        "ref-nielsen-chuang",
        "ref-swap-routing",
        "ref-miettinen",
    ):
        assert f'id="{anchor}"' in html, f"missing reference anchor: {anchor}"


def test_spec_honesty_note_qec_constant(client):
    """The QEC-constant honesty note flags the 0.1 vs 0.03 difference."""
    r = client.get("/spec")
    html = r.data.decode()
    assert "honesty-note" in html
    assert "0.03" in html and "0.1" in html
    # The note explicitly mentions Fowler
    assert "Fowler" in html


def test_benchmarks_page(client):
    r = client.get("/benchmarks")
    assert r.status_code == 200
    html = r.data.decode()
    assert "bench-table" in html or "bench-summary" in html


# ---------- API ----------


def test_list_fixtures(client):
    r = client.get("/api/fixtures")
    assert r.status_code == 200
    d = r.get_json()
    assert "mini4.json" in d["fixtures"]
    assert "simple4_v3.qasm" in d["qasm"]


def test_compile_returns_four_way(client):
    r = client.post(
        "/api/compile",
        data={"fixture": "mini4.json", "objective": "mixed:30"},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, r.get_data(as_text=True)
    d = r.get_json()
    # Payload shape
    assert "original_svg" in d and ("<svg" in d["original_svg"] or "<?xml" in d["original_svg"])
    assert "plans" in d and len(d["plans"]) == 3
    keys = {p["key"] for p in d["plans"]}
    assert keys == {"all_T", "all_I", "mosaic"}
    assert d["winner"] in keys or d["winner"] is None
    assert d["circuit_summary"]["n_qubits"] == 4
    assert d["verify"]["ok"] is True


def test_compile_winner_is_argmin(client):
    r = client.post(
        "/api/compile",
        data={"fixture": "mini4.json", "objective": "mixed:30"},
        content_type="multipart/form-data",
    )
    d = r.get_json()
    feasible = [p for p in d["plans"] if p.get("feasible")]
    min_cost = min(p["cost"] for p in feasible)
    winner_plan = next(p for p in d["plans"] if p["key"] == d["winner"])
    assert abs(winner_plan["cost"] - min_cost) < 1e-9


def test_compile_infeasible_all_T_on_mosaic8p(client):
    """mosaic8_p.json has transmon.qubits=4 but n=8 → all-T infeasible."""
    r = client.post(
        "/api/compile",
        data={"fixture": "mosaic8_p.json", "objective": "mixed:30"},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    d = r.get_json()
    all_T = next(p for p in d["plans"] if p["key"] == "all_T")
    assert all_T["feasible"] is False
    assert "reason" in all_T


def test_compile_upload_qasm3(client):
    qasm3 = (
        b"OPENQASM 3.0;\n"
        b"include \"stdgates.inc\";\n"
        b"qubit[3] q;\n"
        b"h q[0]; h q[1]; h q[2];\n"
        b"cx q[0], q[1];\n"
        b"cz q[1], q[2];\n"
    )
    r = client.post(
        "/api/compile",
        data={
            "objective": "mixed:30",
            "file": (io.BytesIO(qasm3), "circuit.qasm"),
        },
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, r.get_data(as_text=True)
    d = r.get_json()
    assert d["circuit_summary"]["n_qubits"] == 3
    assert d["verify"]["ok"] is True


def test_download_after_compile(client):
    r = client.post(
        "/api/compile",
        data={"fixture": "mini4.json", "objective": "mixed:30"},
        content_type="multipart/form-data",
    )
    d = r.get_json()
    sid = d["session_id"]
    r2 = client.get(f"/api/download/{sid}/plan.json")
    assert r2.status_code == 200
    plan = json.loads(r2.data)
    assert plan["version"] == "v2"
    # 404 on non-existent
    assert client.get(f"/api/download/{sid}/nope.json").status_code == 404
    # traversal blocked
    assert client.get(f"/api/download/{sid}/../../etc/passwd").status_code in (400, 404)


def test_bad_objective_returns_400(client):
    r = client.post(
        "/api/compile",
        data={"fixture": "mini4.json", "objective": "garbage"},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400
    assert "objective" in r.get_json()["error"].lower()


def test_no_circuit_returns_400(client):
    r = client.post(
        "/api/compile",
        data={"objective": "mixed:30"},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400


def test_api_benchmarks_matrix(client):
    r = client.get("/api/benchmarks")
    assert r.status_code == 200
    d = r.get_json()
    assert "rows" in d and "objectives" in d and "summary" in d
    assert set(d["objectives"]) == {"fidelity", "time", "mixed:30"}
    fixture_names = [row["fixture"] for row in d["rows"]]
    assert "mini4.json" in fixture_names
    assert "normal10_long.json" in fixture_names
    # Summary shape now includes strict_wins / ties / losses.
    s = d["summary"]
    assert s["n_cells"] > 0
    assert s["mosaic_wins"] >= 0
    assert s["n_fixtures"] > 0
    for key in ("strict_wins", "ties", "losses"):
        assert key in s, f"summary missing {key}"
    # Sum invariant: strict_wins + ties + losses + <cells-without-both-baselines> == n_cells.
    # For our fixtures all cells have at least one feasible baseline OR are counted
    # as strict wins (both baselines infeasible → MOSAIC wins by default).
    assert s["strict_wins"] + s["ties"] + s["losses"] <= s["n_cells"]
    # A cell has the three plans + winner
    row = next(r for r in d["rows"] if r["fixture"] == "mini4.json")
    cell = row["objectives"]["fidelity"]
    assert set(cell) >= {"all_T", "all_I", "mosaic", "winner"}


def test_api_benchmarks_dominance_invariant(client):
    """MOSAIC must never LOSE to a homogeneous baseline. Losses == 0 is the
    dominance invariant; a nonzero value would be a real regression."""
    d = client.get("/api/benchmarks").get_json()
    assert d["summary"]["losses"] == 0, (
        f"MOSAIC lost on {d['summary']['losses']} cell(s) — dominance invariant broken"
    )


@pytest.mark.parametrize("route", ["/", "/description", "/spec", "/architecture", "/benchmarks"])
def test_public_pages_have_no_internal_tokens(client, route):
    """Public pages must not leak internal engineering vocabulary.

    A quantum researcher landing cold on the site sees ONE compiler called
    MOSAIC compared against two homogeneous baselines. Implementation IDs
    (M-numbers) and the v1/v2 planner split must not appear in rendered copy.
    """
    import re
    r = client.get(route)
    assert r.status_code == 200
    html = r.data.decode()

    # Strip anything that looks like a code element or file reference so we
    # don't false-positive on <code>planner_v2.py</code> or a test filename.
    stripped = re.sub(r"<code[^>]*>.*?</code>", "", html, flags=re.DOTALL)
    stripped = re.sub(r"<pre[^>]*>.*?</pre>", "", stripped, flags=re.DOTALL)
    # Also strip mermaid blocks — they may contain node names we allow.
    stripped = re.sub(r'<div class="mermaid">.*?</div>', "", stripped, flags=re.DOTALL)

    # Forbidden: standalone M<digit> tokens (internal engineering IDs).
    m_hits = re.findall(r"\bM\d+\b", stripped)
    assert not m_hits, f"{route}: found internal M-numbers in rendered copy: {m_hits[:5]}"

    # Forbidden: standalone v1 / v2 tokens in prose.
    v_hits = re.findall(r"\bv[12]\b", stripped)
    assert not v_hits, f"{route}: found v1/v2 in rendered copy: {v_hits[:5]}"


def test_api_benchmarks_cached(client, app):
    """Second call should reuse the cached matrix."""
    r1 = client.get("/api/benchmarks").get_json()
    assert app.config["MOSAIC_BENCH_CACHE"] is not None
    r2 = client.get("/api/benchmarks").get_json()
    assert r1 == r2
