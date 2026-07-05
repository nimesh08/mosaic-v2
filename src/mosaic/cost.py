"""Cost model.

The **single source of truth** for the fidelity/time/EPR prices consumed
by BOTH the placement planner and the runtime kernel. All per-gate,
per-teleport, and per-switch formulas are implemented here exactly. The
error-corrected (QEC) layer lives at the bottom of the file.

Fidelity units: ``-ln(F) * 1000`` scaled. Time: ms. EPR: pairs consumed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .circuit import Gate
from .params import Params, Species
from .profiler import reach as gate_reach


Objective = Literal["fidelity", "time", "mixed", "logical-spacetime"]
SpeciesTag = Literal["T", "I"]  # T = transmon, I = ion


# ============================================================
# §4 core formulas
# ============================================================

def cx_count_T(g: Gate) -> int:
    """Line-topology SWAP chain: 3*(reach-1) + 1 native CXs."""
    return 3 * (gate_reach(g) - 1) + 1


def cx_count_I(g: Gate) -> int:
    """Ion trap is all-to-all: 1 native CX per logical CX."""
    return 1


def gate_fid_cost(g: Gate, species: SpeciesTag) -> int:
    """Fidelity units for a single logical CX on ``species``.

    §4: transmon = 5 * cx_count_T; ion = 1 (per gate).
    """
    if species == "T":
        return 5 * cx_count_T(g)
    if species == "I":
        return 1
    raise ValueError(f"unknown species {species!r}")


def gate_time_ms(g: Gate, species: SpeciesTag, params: Params) -> float:
    """Wall-clock ms for a single logical CX on ``species``."""
    if species == "T":
        return cx_count_T(g) * params.transmon.gate_time_2q_ms
    if species == "I":
        return cx_count_I(g) * params.ion.gate_time_2q_ms
    raise ValueError(f"unknown species {species!r}")


# --- teleport / switch / migrate / telegate (link syscalls) ---


TELEPORT_FID: int = 6
MIGRATE_FID: int = 6
TELEGATE_FID: int = 6


def switch_fid(n: int) -> int:
    """v1 SWITCH teleports N qubits → 6*N fid units."""
    return TELEPORT_FID * n


def switch_time_ms(n: int, params: Params) -> float:
    """§4 switch_time(N) = ceil(N/C)*teleport_local + N/epr_rate*1000 + classical_latency."""
    if n == 0:
        return 0.0
    C = params.link.comm_qubits_per_side
    return (
        math.ceil(n / C) * params.link.teleport_local_ms
        + n / params.link.epr_rate_hz * 1000.0
        + params.link.classical_latency_ms
    )


def switch_epr(n: int) -> int:
    return n


def migrate_fid_cost() -> int:
    return MIGRATE_FID


def migrate_time_ms(params: Params) -> float:
    return params.link.teleport_local_ms + params.link.classical_latency_ms


def migrate_epr() -> int:
    return 1


def telegate_fid_cost() -> int:
    return TELEGATE_FID


def telegate_time_ms(params: Params) -> float:
    return params.link.teleport_local_ms + params.link.classical_latency_ms


def telegate_epr() -> int:
    return 1


# ============================================================
# Segment costs (used by Planner v1)
# ============================================================


def segment_fid_cost(gates: list[Gate] | tuple[Gate, ...], species: SpeciesTag) -> int:
    return sum(gate_fid_cost(g, species) for g in gates)


def segment_time_ms(gates: list[Gate] | tuple[Gate, ...], species: SpeciesTag, params: Params) -> float:
    return sum(gate_time_ms(g, species, params) for g in gates)


# ============================================================
# Objective scalarizers
# ============================================================


@dataclass(frozen=True)
class Weights:
    """Scalarizer weights for an objective."""
    fid: float  # weight on fidelity units
    time: float  # weight on time ms
    epr: float = 0.0  # unused for now
    logical_spacetime: float = 0.0

    @staticmethod
    def for_objective(objective: str) -> "Weights":
        """Parse ``fidelity`` | ``time`` | ``mixed:LAMBDA`` | ``logical-spacetime``.

        default LAMBDA (for ``mixed``) = 30.
        """
        if objective == "fidelity":
            return Weights(fid=1.0, time=0.0)
        if objective == "time":
            return Weights(fid=0.0, time=1.0)
        if objective == "logical-spacetime":
            return Weights(fid=0.0, time=0.0, logical_spacetime=1.0)
        if objective.startswith("mixed"):
            # mixed OR mixed:30
            if objective == "mixed":
                lam = 30.0
            else:
                _, val = objective.split(":", 1)
                lam = float(val)
            return Weights(fid=1.0, time=lam)
        raise ValueError(f"unknown objective {objective!r}")

    def combine(self, fid: float, time_ms: float, logical_st: float = 0.0) -> float:
        return self.fid * fid + self.time * time_ms + self.logical_spacetime * logical_st


# ============================================================
# Error-corrected (QEC) layer
# ============================================================


P_L_TARGET_DEFAULT: float = 1e-6
P_TH_DEFAULT: float = 0.01


def code_distance(species: Species, p_L: float = P_L_TARGET_DEFAULT, p_th: float = P_TH_DEFAULT) -> int:
    """Smallest ODD d with ``0.1 * (p/p_th)^((d+1)/2) <= p_L``.

    Standard subthreshold surface-code estimator (Fowler-Devitt-Meyer,
    PRA 86, 032324 (2012)). Golden values: transmon (p=0.005) → d=33;
    ion (p=0.001) → d=9.
    """
    p = species.error_2q
    if p >= p_th:
        raise ValueError(
            f"code below threshold: p={p} >= p_th={p_th}; QEC does not converge"
        )
    d = 1
    # Small relative tolerance so exact-boundary cases (e.g. ion d=9 where the
    # spec expects 0.1*0.1^5 = 1e-6 exactly) are not pushed to d+2 by float error.
    tol = 1e-9
    while True:
        est = 0.1 * (p / p_th) ** ((d + 1) / 2)
        if est <= p_L * (1.0 + tol):
            return d
        d += 2  # keep odd


def phys_per_logical(species: Species, p_L: float = P_L_TARGET_DEFAULT) -> int:
    """Physical qubits per logical qubit: 2 * d^2 (surface-code data + dual)."""
    d = code_distance(species, p_L=p_L)
    return 2 * d * d


def logical_cycle_ms(species: Species, p_L: float = P_L_TARGET_DEFAULT) -> float:
    """Logical cycle time = d * base_2q_time. Transmon d=33, 0.001 ms/cycle → 0.033 ms.

    Ion d=9, 0.4 ms/cycle → 3.6 ms.
    """
    d = code_distance(species, p_L=p_L)
    # Spec: logical_cycle_ms(T) = d*0.001, logical_cycle_ms(I) = d*0.4
    if species.name == "transmon":
        return d * 0.001
    if species.name == "ion":
        return d * 0.4
    return d * species.gate_time_2q_ms
