"""OpenQASM importer.

Supports **OpenQASM 2.0** and **OpenQASM 3.0** (auto-detected):

* comments (``//...``)
* ``OPENQASM 2.0;`` or ``OPENQASM 3.0;`` header
* ``include "qelib1.inc";`` (2.0) or ``include "stdgates.inc";`` (3.0)
* ``qreg name[n];`` (2.0) or ``qubit[n] name;`` / ``qubit name;`` (3.0)
* ``h ...`` (recorded implicitly as INIT_H over all qubits, not as a gate)
* ``cx a, b;``
* ``cz a, b;`` → treated as CX-equivalent (same cost class)
* ``barrier ...;`` — logs and skips

Anything else logs a warning and is skipped.

Version dispatch: :func:`import_qasm` sniffs the first ``OPENQASM`` line and
routes to :func:`parse_qasm` (regex-based 2.0 parser, preserves fixture
determinism) or :func:`_import_qasm3_via_qiskit` (delegates to
``qiskit.qasm3.loads`` — handles the full 3.0 spec).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

from .circuit import Circuit

log = logging.getLogger(__name__)


_QREG_RE = re.compile(r"qreg\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*;")
_H_RE = re.compile(r"h\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*;")
_CX_RE = re.compile(r"cx\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*,\s*([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*;")
_CZ_RE = re.compile(r"cz\s+([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*,\s*([A-Za-z_]\w*)\s*\[\s*(\d+)\s*\]\s*;")
_BARRIER_RE = re.compile(r"barrier\b.*;")
_VERSION_RE = re.compile(r"OPENQASM\s+([0-9]+)(?:\.[0-9]+)?\s*;")


def _sniff_version(text: str) -> int:
    """Return 2 or 3 based on the first ``OPENQASM x.y;`` header found.

    Defaults to 2 if no header is present (matches OpenQASM 2.0 tradition).
    """
    for raw_line in text.splitlines():
        line = re.sub(r"//.*", "", raw_line).strip()
        if not line:
            continue
        m = _VERSION_RE.match(line)
        if m:
            major = int(m.group(1))
            if major not in (2, 3):
                log.warning("unknown OpenQASM major version %d; treating as 2.0", major)
                return 2
            return major
    log.info("no OPENQASM header found; assuming 2.0")
    return 2


def import_qasm(path: str | Path) -> Circuit:
    """Load an OpenQASM 2.0 or 3.0 file and return a :class:`Circuit`.

    The version is auto-detected from the ``OPENQASM x.y;`` header.
    """
    text = Path(path).read_text()
    return parse_qasm_any(text)


def parse_qasm_any(text: str) -> Circuit:
    """Parse ``text`` as OpenQASM 2 or 3 depending on its header."""
    version = _sniff_version(text)
    if version == 3:
        return _import_qasm3_via_qiskit(text)
    return parse_qasm(text)


def parse_qasm(text: str) -> Circuit:
    """OpenQASM 2.0 subset parser (regex-based).

    Kept intentionally strict so the frozen fixtures parse deterministically.
    """
    n = None
    gates: list[tuple[int, int, int]] = []
    next_col_for_qubit: dict[int, int] = {}
    seen_qreg_name: str | None = None

    for raw_line in text.splitlines():
        line = re.sub(r"//.*", "", raw_line).strip()
        if not line:
            continue
        if line.startswith("OPENQASM"):
            continue
        if line.startswith("include"):
            continue
        m = _QREG_RE.match(line)
        if m:
            if seen_qreg_name is not None:
                log.warning("multiple qreg declarations; using first only: %s", line)
                continue
            seen_qreg_name = m.group(1)
            n = int(m.group(2))
            continue
        m = _H_RE.match(line)
        if m:
            # Track H at time 0 (INIT_H). We don't record H as a gate;
            # the emitter always emits INIT_H over all qubits.
            continue
        m = _CX_RE.match(line)
        if m:
            a, b = int(m.group(2)), int(m.group(4))
            col = max(next_col_for_qubit.get(a, 0), next_col_for_qubit.get(b, 0)) + 1
            gates.append((col, a, b))
            next_col_for_qubit[a] = col
            next_col_for_qubit[b] = col
            continue
        m = _CZ_RE.match(line)
        if m:
            # Cost-class-wise identical to CX (one 2q gate, same reach).
            a, b = int(m.group(2)), int(m.group(4))
            col = max(next_col_for_qubit.get(a, 0), next_col_for_qubit.get(b, 0)) + 1
            gates.append((col, a, b))
            next_col_for_qubit[a] = col
            next_col_for_qubit[b] = col
            continue
        if _BARRIER_RE.match(line):
            log.info("barrier ignored: %s", line)
            continue
        log.warning("qasm: skipping unsupported line: %r", line)

    if n is None:
        raise ValueError("qasm: no qreg declaration found")

    return Circuit.from_dict({"n_qubits": n, "gates": [list(g) for g in gates]})


def _import_qasm3_via_qiskit(text: str) -> Circuit:
    """Parse OpenQASM 3.0 by delegating to :func:`qiskit.qasm3.loads`.

    Extracts ``cx`` and ``cz`` two-qubit gates in program order; every other
    operation (single-qubit gates, measurements, barriers, control flow,
    subroutines, timing) is logged and skipped — mirroring the 2.0 path's
    "only two-qubit CX/CZ affects placement" policy.

    Column assignment is the same greedy algorithm the 2.0 parser uses:
    a gate lands in the earliest column where neither qubit is used.
    """
    try:
        from qiskit.qasm3 import loads as qasm3_loads
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "qiskit.qasm3 not available. Install with: pip install qiskit_qasm3_import"
        ) from e

    qc = qasm3_loads(text)

    gates: list[tuple[int, int, int]] = []
    col_of_q: dict[int, int] = {}

    for inst in qc.data:
        op = inst.operation
        name = op.name.lower() if isinstance(op.name, str) else str(op.name)
        qubits = [qc.find_bit(q).index for q in inst.qubits]

        if name in ("cx", "cz"):
            if len(qubits) != 2:
                log.warning("qasm3: %s with %d qubits (expected 2), skipping", name, len(qubits))
                continue
            a, b = qubits[0], qubits[1]
            if a == b:
                log.warning("qasm3: self-loop %s on q%d, skipping", name, a)
                continue
            col = max(col_of_q.get(a, 0), col_of_q.get(b, 0)) + 1
            gates.append((col, a, b))
            col_of_q[a] = col
            col_of_q[b] = col
            continue
        if name in ("h", "barrier"):
            # 'h' is absorbed into INIT_H; barrier is a scheduling hint we ignore.
            continue
        log.warning("qasm3: skipping unsupported op %r on qubits %s", name, qubits)

    return Circuit.from_dict({"n_qubits": qc.num_qubits, "gates": [list(g) for g in gates]})
