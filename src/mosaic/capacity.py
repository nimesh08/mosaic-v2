"""Capacity model.

Enforces per-species ``qubits`` limits, tracks residency, and raises
actionable errors when a plan exceeds capacity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .params import Params


class CapacityError(ValueError):
    """Raised when a residency placement exceeds machine capacity."""


@dataclass
class Residency:
    """Per-qubit residency table, plus per-species capacity."""
    assignment: dict[int, str] = field(default_factory=dict)  # q -> "T"|"I"
    params: Params | None = None

    def species_of(self, q: int) -> str:
        return self.assignment[q]

    def qubits_on(self, sp: str) -> set[int]:
        return {q for q, s in self.assignment.items() if s == sp}

    def n_on(self, sp: str) -> int:
        return sum(1 for s in self.assignment.values() if s == sp)

    def capacity(self, sp: str) -> int:
        assert self.params is not None, "Residency without params has no capacity"
        return self.params.species(sp).qubits

    def free_slots(self, sp: str) -> int:
        return self.capacity(sp) - self.n_on(sp)

    def check(self, at_col: int | None = None) -> None:
        for sp in ("T", "I"):
            if self.n_on(sp) > self.capacity(sp):
                q_on = sorted(self.qubits_on(sp))
                loc = f" at col {at_col}" if at_col is not None else ""
                raise CapacityError(
                    f"cannot place {len(q_on)} qubits {q_on} on species {sp!r} "
                    f"(capacity {self.capacity(sp)}){loc}"
                )

    def set_species(self, q: int, sp: str) -> None:
        self.assignment[q] = sp

    def clone(self) -> "Residency":
        return Residency(assignment=dict(self.assignment), params=self.params)


def check_feasibility(demand_T: Iterable[int], capacity_T: int, window_label: str = "") -> None:
    """Raise if ``demand_T`` can't fit on transmon capacity."""
    demand_T = list(demand_T)
    if len(demand_T) > capacity_T:
        raise CapacityError(
            f"cannot place q{demand_T} ({len(demand_T)}) on transmon "
            f"capacity {capacity_T}{(' at ' + window_label) if window_label else ''}"
        )
