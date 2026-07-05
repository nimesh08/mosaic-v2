"""Verifier.

* **Statevector equivalence**: fidelity between the compiled program's
  simulate-mode output and the original circuit's statevector must be
  ``>= 1 - 1e-9``. Bounded to circuits with ``n_qubits <= 24``.
* **Accounting parity**: the runtime ledger matches the planner's cost /
  fid / time / epr / switch counters to ±1e-9.
* **Dominance**: MOSAIC's plan cost is at most the best homogeneous
  baseline on every fixture plus 50 seeded random circuits.
* **Exhaustive optimality**: on tiny instances (`n_qubits * n_windows <= 12`),
  MOSAIC's plan matches the argmin over all per-qubit species assignments.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .circuit import Circuit
from .cost import Weights
from .isa import Program
from .params import Params
from .planner_v1 import PlanV1
from .runtime import Ledger, run_ledger, run_simulate


# ============================================================
# T1 — statevector equivalence
# ============================================================


@dataclass
class VerifyResult:
    ok: bool
    detail: str
    fidelity: float | None = None


def circuit_statevector(circuit: Circuit, n_aux: int = 0) -> "Statevector":  # noqa: F821
    """The reference statevector: apply the raw CX list to |+>^n on the
    logical qubits, tensored with |+>^n_aux on the auxiliary register.

    Every teleportation ancilla pair ends in |+>|+> in our deferred-measurement
    unitary, so tensoring |+>^n_aux onto the reference lets us compare
    Statevectors directly without partial-tracing (much faster).
    """
    from qiskit import QuantumCircuit
    total = circuit.n_qubits + n_aux
    qc = QuantumCircuit(total)
    for q in range(total):
        qc.h(q)
    for _, a, b in circuit.gates:
        qc.cx(a, b)
    from qiskit.quantum_info import Statevector
    return Statevector.from_instruction(qc)


def verify_equivalence(program: Program, circuit: Circuit, atol: float = 1e-9) -> VerifyResult:
    if circuit.n_qubits > 24:
        return VerifyResult(True, f"skipped: n_qubits={circuit.n_qubits} > 24")
    from qiskit.quantum_info import state_fidelity

    from .runtime import n_aux_qubits

    n_aux = n_aux_qubits(program)
    if circuit.n_qubits + n_aux > 24:
        return VerifyResult(True, f"skipped: total qubits {circuit.n_qubits + n_aux} > 24")
    ref = circuit_statevector(circuit, n_aux=n_aux)
    got = run_simulate(program)
    f = state_fidelity(ref, got)
    ok = f >= 1.0 - atol
    return VerifyResult(ok=ok, detail=f"state_fidelity={f:.12f}", fidelity=float(f))


# ============================================================
# T2 — Runtime ledger matches Planner
# ============================================================


def verify_accounting_v1(program: Program, plan: PlanV1, params: Params, atol: float = 1e-9) -> VerifyResult:
    """Compare Runtime ledger scalar cost to plan.cost (both under the SAME weights)."""
    ledger: Ledger = run_ledger(program, params)
    weights = Weights.for_objective(plan.objective)
    scalar = weights.combine(ledger.fidelity_units, ledger.time_ms)
    if not (abs(scalar - plan.cost) < atol):
        return VerifyResult(False, f"ledger scalar {scalar} != plan.cost {plan.cost}")
    if ledger.fidelity_units != plan.fid_units:
        return VerifyResult(False, f"fid {ledger.fidelity_units} != {plan.fid_units}")
    if abs(ledger.time_ms - plan.time_ms) > 1e-9:
        return VerifyResult(False, f"time {ledger.time_ms} != {plan.time_ms}")
    if ledger.epr_pairs != plan.epr_pairs:
        return VerifyResult(False, f"epr {ledger.epr_pairs} != {plan.epr_pairs}")
    if ledger.n_switches != plan.n_switches:
        return VerifyResult(False, f"switches {ledger.n_switches} != {plan.n_switches}")
    return VerifyResult(True, "ledger matches plan")


# ============================================================
# Property tests
# ============================================================
# See tests/test_M10_verifier.py for concrete assertions.
