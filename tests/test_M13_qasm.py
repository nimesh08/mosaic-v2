"""OpenQASM importer tests (2.0 subset + 3.0 via qiskit)."""
from __future__ import annotations

import shutil

from click.testing import CliRunner

from mosaic.cli import main as cli_main
from mosaic.qasm_import import import_qasm, parse_qasm, parse_qasm_any
from tests._paths import FIXTURES, PARAMS_DIR


def test_import_simple4():
    c = import_qasm(FIXTURES / "qasm" / "simple4.qasm")
    assert c.n_qubits == 4
    # 4 CX/CZ gates (barrier ignored, H excluded)
    assert c.n_gates == 4


def test_import_ghz5():
    c = import_qasm(FIXTURES / "qasm" / "ghz5.qasm")
    assert c.n_qubits == 5
    assert c.n_gates == 4
    # Columns should be sequential due to dependency chain
    cols = sorted({g[0] for g in c.gates})
    assert cols == [1, 2, 3, 4]


def test_unknown_ops_skipped():
    text = """
    OPENQASM 2.0;
    qreg q[2];
    h q[0];
    rz(0.5) q[1];
    cx q[0], q[1];
    """
    c = parse_qasm(text)
    assert c.n_qubits == 2
    assert c.n_gates == 1


def test_cz_becomes_cx_class():
    text = """
    OPENQASM 2.0;
    qreg q[3];
    cz q[0], q[1];
    cz q[1], q[2];
    """
    c = parse_qasm(text)
    assert c.n_gates == 2


# ---------- OpenQASM 3.0 ----------


def test_import_qasm3_simple4():
    """Simple4 in OpenQASM 3.0 gives the same 4 two-qubit gates as 2.0."""
    c = import_qasm(FIXTURES / "qasm" / "simple4_v3.qasm")
    assert c.n_qubits == 4
    assert c.n_gates == 4
    # cx q[0],q[1]  cz q[1],q[2]  cx q[2],q[3]  cx q[0],q[3]
    assert (1, 0, 1) in c.gates
    assert (2, 1, 2) in c.gates
    assert (3, 2, 3) in c.gates
    assert (4, 0, 3) in c.gates


def test_import_qasm3_matches_qasm2_equivalent():
    """The same logical circuit written in 2.0 and 3.0 parses to identical gates."""
    text2 = """
    OPENQASM 2.0;
    include "qelib1.inc";
    qreg q[3];
    h q[0]; h q[1]; h q[2];
    cx q[0], q[1];
    cz q[1], q[2];
    """
    text3 = """
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[3] q;
    h q[0]; h q[1]; h q[2];
    cx q[0], q[1];
    cz q[1], q[2];
    """
    c2 = parse_qasm_any(text2)
    c3 = parse_qasm_any(text3)
    assert c2.n_qubits == c3.n_qubits == 3
    assert c2.gates == c3.gates == ((1, 0, 1), (2, 1, 2))


def test_qasm3_barrier_and_unknown_ops_ignored():
    """QASM 3 barriers and non-CX/CZ single-qubit ops are skipped, not errored."""
    text = """
    OPENQASM 3.0;
    include "stdgates.inc";
    qubit[2] q;
    h q[0];
    rz(0.5) q[1];
    barrier q;
    cx q[0], q[1];
    """
    c = parse_qasm_any(text)
    assert c.n_qubits == 2
    assert c.gates == ((1, 0, 1),)


def test_qasm3_version_sniffer():
    """The sniffer routes 3.x headers to the qiskit path and 2.x to the regex path."""
    from mosaic.qasm_import import _sniff_version
    assert _sniff_version("OPENQASM 2.0;\nqreg q[1];\n") == 2
    assert _sniff_version("OPENQASM 3.0;\nqubit[1] q;\n") == 3
    assert _sniff_version("// leading comment\nOPENQASM 3;\nqubit[1] q;\n") == 3
    assert _sniff_version("no header at all\n") == 2  # default


def test_cli_compile_qasm_flag_end_to_end(tmp_path):
    """`mosaic compile --qasm path.qasm --out out/` produces the six output files."""
    workdir = tmp_path / "work"
    shutil.copytree(FIXTURES, workdir / "fixtures")
    shutil.copytree(PARAMS_DIR, workdir / "params")

    runner = CliRunner()
    result = runner.invoke(
        cli_main,
        [
            "compile",
            "--qasm", str(workdir / "fixtures" / "qasm" / "simple4_v3.qasm"),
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


def test_cli_compile_rejects_both_json_and_qasm(tmp_path):
    """Passing both a positional JSON and --qasm should fail with a UsageError."""
    workdir = tmp_path / "work"
    shutil.copytree(FIXTURES, workdir / "fixtures")
    shutil.copytree(PARAMS_DIR, workdir / "params")

    runner = CliRunner()
    result = runner.invoke(
        cli_main,
        [
            "compile",
            str(workdir / "fixtures" / "mini4.json"),
            "--qasm", str(workdir / "fixtures" / "qasm" / "simple4_v3.qasm"),
            "--out", str(workdir / "out"),
        ],
    )
    assert result.exit_code != 0
    assert "not both" in result.output.lower() or "either" in result.output.lower()
