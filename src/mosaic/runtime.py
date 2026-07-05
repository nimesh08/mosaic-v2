"""Runtime kernel.

Two runtime modes:

* ``ledger``: pure accounting from :mod:`mosaic.cost`. Zero simulation cost.
  Fast; used to bill every plan into a ledger (time, fidelity, EPR).
* ``simulate``: builds an equivalent unitary Qiskit circuit — teleportation
  is expanded in **deferred-measurement form** (a Bell pair plus a CX and
  controlled-Z, then a SWAP to relocate the logical qubit). No mid-circuit
  measurements ⇒ ``Statevector`` works in Qiskit ≥1.0.

Two clocks: ``t_T`` and ``t_I``. Local CX advances its own clock; MIGRATE
and TELEGATE synchronise (max) then advance both.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .cost import (
    gate_fid_cost,
    gate_time_ms,
    migrate_epr,
    migrate_fid_cost,
    migrate_time_ms,
    switch_epr,
    switch_fid,
    switch_time_ms,
    telegate_epr,
    telegate_fid_cost,
    telegate_time_ms,
)
from .isa import CX, Halt, InitH, Migrate, Program, Switch, Telegate
from .params import Params


# ============================================================
# Ledger
# ============================================================


@dataclass
class Ledger:
    time_ms: float = 0.0
    fidelity_units: int = 0  # -ln(F)*1000 units; smaller is better
    epr_pairs: int = 0
    n_switches: int = 0
    n_migrations: int = 0
    n_telegates: int = 0
    per_phase: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_ms": self.time_ms,
            "fidelity_units": self.fidelity_units,
            "epr_pairs": self.epr_pairs,
            "n_switches": self.n_switches,
            "n_migrations": self.n_migrations,
            "n_telegates": self.n_telegates,
            "per_phase": self.per_phase,
        }


# ============================================================
# Ledger-only runtime
# ============================================================


def _run_ledger_v1(program: Program, params: Params) -> Ledger:
    ledger = Ledger()
    for ins in program.instructions:
        if isinstance(ins, InitH):
            continue
        elif isinstance(ins, CX):
            g = (ins.col, ins.a, ins.b)
            ledger.fidelity_units += gate_fid_cost(g, ins.species)  # type: ignore[arg-type]
            ledger.time_ms += gate_time_ms(g, ins.species, params)  # type: ignore[arg-type]
        elif isinstance(ins, Switch):
            n = ins.n
            ledger.fidelity_units += switch_fid(n)
            ledger.time_ms += switch_time_ms(n, params)
            ledger.epr_pairs += switch_epr(n)
            ledger.n_switches += 1
        elif isinstance(ins, Halt):
            break
        else:
            raise ValueError(f"v1 runtime: unexpected instruction {ins!r}")
    return ledger


def _run_ledger_v2(program: Program, params: Params, epr_buffer: int | None = None) -> Ledger:
    """Two-clock runtime for MOSAIC programs.

    Local CX only advances the clock of its own machine. MIGRATE and TELEGATE
    are sync barriers: both clocks jump to max, then both add the op time.
    """
    ledger = Ledger()
    t_T = 0.0
    t_I = 0.0
    # EPR buffer state
    epr_stock = float(epr_buffer) if epr_buffer is not None else float("inf")
    epr_cap = float(epr_buffer) if epr_buffer is not None else float("inf")
    # ms per EPR replenishment
    epr_period_ms = (1.0 / params.link.epr_rate_hz) * 1000.0 if epr_buffer is not None else 0.0
    last_refill_time = 0.0

    def _consume_epr(k: int, sync_time: float) -> float:
        """Consume k EPR pairs from the buffer, refilling as needed. Return
        the earliest time we can proceed (>= sync_time)."""
        nonlocal epr_stock, last_refill_time
        if epr_buffer is None:
            return sync_time
        # Refill up to now.
        elapsed = max(0.0, sync_time - last_refill_time)
        refilled = min(epr_cap - epr_stock, elapsed / epr_period_ms)
        epr_stock = min(epr_cap, epr_stock + refilled)
        last_refill_time = sync_time
        if epr_stock >= k:
            epr_stock -= k
            return sync_time
        # Otherwise block until refilled.
        needed = k - epr_stock
        wait = needed * epr_period_ms
        epr_stock = 0.0
        last_refill_time = sync_time + wait
        return sync_time + wait

    for ins in program.instructions:
        if isinstance(ins, InitH):
            continue
        elif isinstance(ins, CX):
            g = (ins.col, ins.a, ins.b)
            dt = gate_time_ms(g, ins.species, params)  # type: ignore[arg-type]
            fid = gate_fid_cost(g, ins.species)  # type: ignore[arg-type]
            ledger.fidelity_units += fid
            if ins.species == "T":
                t_T += dt
            else:
                t_I += dt
        elif isinstance(ins, Migrate):
            sync = max(t_T, t_I)
            sync = _consume_epr(migrate_epr(), sync)
            dt = migrate_time_ms(params)
            t_T = sync + dt
            t_I = sync + dt
            ledger.fidelity_units += migrate_fid_cost()
            ledger.epr_pairs += migrate_epr()
            ledger.n_migrations += 1
        elif isinstance(ins, Telegate):
            sync = max(t_T, t_I)
            sync = _consume_epr(telegate_epr(), sync)
            dt = telegate_time_ms(params)
            t_T = sync + dt
            t_I = sync + dt
            ledger.fidelity_units += telegate_fid_cost()
            ledger.epr_pairs += telegate_epr()
            ledger.n_telegates += 1
        elif isinstance(ins, Switch):
            sync = max(t_T, t_I)
            sync = _consume_epr(switch_epr(ins.n), sync)
            dt = switch_time_ms(ins.n, params)
            t_T = sync + dt
            t_I = sync + dt
            ledger.fidelity_units += switch_fid(ins.n)
            ledger.epr_pairs += switch_epr(ins.n)
            ledger.n_switches += 1
        elif isinstance(ins, Halt):
            break
        else:
            raise ValueError(f"v2 runtime: unexpected instruction {ins!r}")
    ledger.time_ms = max(t_T, t_I)  # makespan
    ledger.per_phase.append({"t_T": t_T, "t_I": t_I, "epr_stock": epr_stock if epr_buffer is not None else None})
    return ledger


def run_ledger(program: Program, params: Params, epr_buffer: int | None = None) -> Ledger:
    """Dispatch on program version. ``epr_buffer`` opts into the v2 buffer model."""
    if program.version == "v1":
        return _run_ledger_v1(program, params)
    return _run_ledger_v2(program, params, epr_buffer=epr_buffer)


# ============================================================
# Simulate mode — Qiskit statevector
# ============================================================
#
# Design: we simulate the CIRCUIT-LEVEL behaviour of the program on the
# logical qubits only. Native transpilation to a topology-restricted SWAP
# chain would produce EQUIVALENT statevectors up to a permutation; the T1
# equivalence check compares against the same-order logical program on the
# ORIGINAL circuit, so we can safely simulate CX directly regardless of
# ``species``. What we DO expand is teleportation (SWITCH / MIGRATE /
# TELEGATE) into a deferred-measurement unitary block over auxiliary qubits.


def _build_simulate(program: Program) -> "QuantumCircuit":  # noqa: F821
    from qiskit import QuantumCircuit, QuantumRegister

    # Layout: logical qubits 0..n-1 at fixed indices; auxiliaries appended
    # for each teleportation event.
    n = program.n_qubits
    logical = QuantumRegister(n, "q")

    # First pass: count auxiliaries needed.
    # SWITCH uses 2*N aux (Bell pair per qubit).
    # MIGRATE and TELEGATE each use 2 aux.
    aux_needed = 0
    for ins in program.instructions:
        if isinstance(ins, Switch):
            aux_needed += 2 * ins.n
        elif isinstance(ins, Migrate):
            aux_needed += 2
        elif isinstance(ins, Telegate):
            aux_needed += 2
    if aux_needed:
        aux = QuantumRegister(aux_needed, "a")
        qc = QuantumCircuit(logical, aux)
    else:
        qc = QuantumCircuit(logical)

    aux_ptr = 0

    def _teleport_unitary(qc: "QuantumCircuit", src: int, a: int, b: int) -> None:  # noqa: F821
        """Deferred-measurement teleport: state at ``src`` ends up at ``b``.

        Uses ancilla pair (a, b) initialised to |0>|0>. Sequence:
            H(a); CX(a, b);   # Bell pair on (a,b)
            CX(src, a); H(src);
            CX(a, b); CZ(src, b);
        After this, qubit b holds the state (modulo global phase in the
        deferred-measurement basis of src and a), and (src, a) are the two
        classical outcomes coherently encoded — for equivalence checking we
        SWAP the destination back into the src slot to preserve indexing.
        """
        qc.h(a)
        qc.cx(a, b)
        qc.cx(src, a)
        qc.h(src)
        qc.cx(a, b)
        qc.cz(src, b)
        # Move logical state back into the ``src`` index so subsequent CXs
        # that address the same logical qubit still work; the two ancillas
        # are left in a garbage state but factor out for statevector fidelity
        # after tracing over them.
        qc.swap(src, b)

    for ins in program.instructions:
        if isinstance(ins, InitH):
            for q in ins.qubits:
                qc.h(q)
        elif isinstance(ins, CX):
            qc.cx(ins.a, ins.b)
        elif isinstance(ins, Switch):
            # Teleport every live qubit; layout uses fresh aux pair per qubit.
            for q in range(program.n_qubits):
                a = n + aux_ptr
                b = n + aux_ptr + 1
                aux_ptr += 2
                _teleport_unitary(qc, q, a, b)
        elif isinstance(ins, Migrate):
            a = n + aux_ptr
            b = n + aux_ptr + 1
            aux_ptr += 2
            _teleport_unitary(qc, ins.q, a, b)
        elif isinstance(ins, Telegate):
            # Non-local CX via a shared Bell pair (deferred-measurement form).
            # Gate teleportation for CNOT with control=ins.a, target=ins.b.
            # After: ancillas end in |+>|+> (verified by hand); the effective
            # operation on (a,b) is CX(a,b). Same invariant as SWITCH teleport.
            aA = n + aux_ptr
            aB = n + aux_ptr + 1
            aux_ptr += 2
            # Prepare Bell pair on (aA, aB):
            qc.h(aA)
            qc.cx(aA, aB)
            # Deferred protocol:  CX(c,aA); CX(aA,aB); CX(aB,t); H(aB); CZ(aB,c)
            qc.cx(ins.a, aA)
            qc.cx(aA, aB)
            qc.cx(aB, ins.b)
            qc.h(aB)
            qc.cz(aB, ins.a)
        elif isinstance(ins, Halt):
            break

    return qc


def run_simulate(program: Program) -> "Statevector":  # noqa: F821
    """Return the full statevector of the program (over logical + aux qubits).

    The aux qubits are used only by teleportation blocks; each teleport
    leaves the ancilla pair in |+>|+> (up to global phase) provided the
    logical qubit was mapped back with the trailing SWAP. This means we can
    compare with a REFERENCE statevector that tensors |+>|+> onto each aux
    pair — much faster than forming DensityMatrix and partial-tracing.
    """
    from qiskit.quantum_info import Statevector

    qc = _build_simulate(program)
    return Statevector.from_instruction(qc)


def n_aux_qubits(program: Program) -> int:
    n = 0
    for ins in program.instructions:
        if isinstance(ins, Switch):
            n += 2 * ins.n
        elif isinstance(ins, Migrate):
            n += 2
        elif isinstance(ins, Telegate):
            n += 2
    return n
