"""Shared ISA (instruction set) for MOSAIC programs.

Every instruction is a small immutable record. A Program is a list of these,
plus a header with metadata (n_qubits, params snapshot, plan-provenance).

See §2 of the spec for full semantics.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


# --- instructions ---


@dataclass(frozen=True)
class InitH:
    op: str = field(default="INIT_H", init=False)
    qubits: tuple[int, ...] = ()


@dataclass(frozen=True)
class CX:
    op: str = field(default="CX", init=False)
    col: int = 0
    a: int = 0
    b: int = 0
    species: str = "T"  # for accounting


@dataclass(frozen=True)
class Switch:
    """v1: teleport EVERY live qubit to ``target``."""
    op: str = field(default="SWITCH", init=False)
    target: str = "I"  # "T" | "I"
    n: int = 0  # number of qubits teleported


@dataclass(frozen=True)
class Migrate:
    """v2: teleport ONE qubit to ``target``."""
    op: str = field(default="MIGRATE", init=False)
    q: int = 0
    target: str = "I"


@dataclass(frozen=True)
class Telegate:
    """v2: single CX across the link WITHOUT moving residency."""
    op: str = field(default="TELEGATE", init=False)
    col: int = 0
    a: int = 0
    b: int = 0
    # species tags of the two endpoints
    sp_a: str = "T"
    sp_b: str = "I"


@dataclass(frozen=True)
class Halt:
    op: str = field(default="HALT", init=False)


Instruction = InitH | CX | Switch | Migrate | Telegate | Halt


@dataclass
class Program:
    n_qubits: int
    instructions: list[Instruction]
    version: str  # "v1" | "v2"
    objective: str = "mixed:30"
    initial_species: str = "T"  # v1 initial machine; v2 residency table lives in header
    initial_residency: dict[int, str] | None = None  # v2

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "n_qubits": self.n_qubits,
            "version": self.version,
            "objective": self.objective,
            "initial_species": self.initial_species,
            "initial_residency": self.initial_residency,
            "instructions": [asdict(i) | {"op": i.op} for i in self.instructions],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Program":
        insts: list[Instruction] = []
        for i in d["instructions"]:
            op = i["op"]
            if op == "INIT_H":
                insts.append(InitH(qubits=tuple(i["qubits"])))
            elif op == "CX":
                insts.append(CX(col=i["col"], a=i["a"], b=i["b"], species=i.get("species", "T")))
            elif op == "SWITCH":
                insts.append(Switch(target=i["target"], n=i["n"]))
            elif op == "MIGRATE":
                insts.append(Migrate(q=i["q"], target=i["target"]))
            elif op == "TELEGATE":
                insts.append(
                    Telegate(col=i["col"], a=i["a"], b=i["b"], sp_a=i.get("sp_a", "T"), sp_b=i.get("sp_b", "I"))
                )
            elif op == "HALT":
                insts.append(Halt())
            else:
                raise ValueError(f"unknown op {op!r}")
        return cls(
            n_qubits=d["n_qubits"],
            instructions=insts,
            version=d.get("version", "v1"),
            objective=d.get("objective", "mixed:30"),
            initial_species=d.get("initial_species", "T"),
            initial_residency=d.get("initial_residency"),
        )
