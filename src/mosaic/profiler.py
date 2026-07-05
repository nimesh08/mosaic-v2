"""Profiler.

Computes per-gate reach, per-column class, interaction graph, and per-qubit
idle windows. Consumed by the partitioner and cost model.

A column is classified as ``"long"`` when at least half its gates are long
reach; formally ``2 * n_long >= n_gates``. The same rule is reused by the
baseline segmenter as its cutter.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .circuit import Circuit, Gate


LONG_REACH = 3  # is_long ⇔ reach >= 3


def reach(g: Gate) -> int:
    _, a, b = g
    return abs(a - b)


def is_long(g: Gate) -> bool:
    return reach(g) >= LONG_REACH


@dataclass(frozen=True)
class ColumnProfile:
    col: int
    gates: tuple[Gate, ...]
    n_gates: int
    n_long: int

    @property
    def klass(self) -> str:
        # long if 2 * n_long >= n_gates
        return "long" if (2 * self.n_long >= self.n_gates and self.n_long > 0) else "local"


@dataclass(frozen=True)
class Profile:
    n_qubits: int
    columns: tuple[ColumnProfile, ...]
    interaction: dict[int, tuple[int, ...]]  # adjacency in the interaction graph
    idle_windows: dict[int, tuple[tuple[int, int], ...]]  # per-qubit (col_lo, col_hi)


def profile(circuit: Circuit) -> Profile:
    cols: list[ColumnProfile] = []
    for col, gates in circuit.columns():
        n_long_col = sum(1 for g in gates if is_long(g))
        cols.append(
            ColumnProfile(col=col, gates=tuple(gates), n_gates=len(gates), n_long=n_long_col)
        )

    # Interaction graph: undirected
    adj: dict[int, set[int]] = {q: set() for q in range(circuit.n_qubits)}
    for _, a, b in circuit.gates:
        adj[a].add(b)
        adj[b].add(a)
    interaction = {q: tuple(sorted(v)) for q, v in adj.items()}

    # Idle windows: for each qubit, the ranges of columns where it has no gate.
    active_cols: dict[int, list[int]] = {q: [] for q in range(circuit.n_qubits)}
    for c, a, b in circuit.gates:
        active_cols[a].append(c)
        active_cols[b].append(c)
    if circuit.gates:
        lo, hi = circuit.column_range
    else:
        lo, hi = 0, 0
    idle: dict[int, tuple[tuple[int, int], ...]] = {}
    for q, cs in active_cols.items():
        cs_sorted = sorted(set(cs))
        gaps: list[tuple[int, int]] = []
        prev = lo - 1
        for c in cs_sorted:
            if c - prev > 1:
                gaps.append((prev + 1, c - 1))
            prev = c
        if prev < hi:
            gaps.append((prev + 1, hi))
        idle[q] = tuple(gaps)

    return Profile(
        n_qubits=circuit.n_qubits,
        columns=tuple(cols),
        interaction=interaction,
        idle_windows=idle,
    )


def active_qubits_in(gates: Iterable[Gate]) -> set[int]:
    """Set of qubits touched by ``gates``."""
    s: set[int] = set()
    for _, a, b in gates:
        s.add(a)
        s.add(b)
    return s
