"""Circuit model.

Circuit is a JSON-loadable list of gates ``(col, a, b)`` operating on
``n_qubits`` logical qubits. Gates in the same column MUST act on disjoint
qubits (else :class:`CircuitError` is raised — mirrors physical parallelism).

The optional ``_params_override`` block in the JSON is exposed via
:attr:`Circuit.params_override` for the loader to apply.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


class CircuitError(ValueError):
    """Raised on malformed circuits (qubit reuse in a column, bad indices, ...)."""


Gate = tuple[int, int, int]  # (column, a, b)


@dataclass(frozen=True)
class Circuit:
    n_qubits: int
    gates: tuple[Gate, ...]
    params_override: dict[str, dict[str, Any]] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str | Path) -> "Circuit":
        p = Path(path)
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise CircuitError(f"{p}: invalid JSON ({e})") from e
        return cls.from_dict(d, source=str(p))

    @classmethod
    def from_dict(cls, d: dict[str, Any], source: str = "<dict>") -> "Circuit":
        if "n_qubits" not in d or "gates" not in d:
            raise CircuitError(f"{source}: missing 'n_qubits' or 'gates'")
        n = int(d["n_qubits"])
        gates_raw = d["gates"]
        gates: list[Gate] = []
        for i, g in enumerate(gates_raw):
            if not isinstance(g, (list, tuple)) or len(g) != 3:
                raise CircuitError(f"{source}: gate {i} is not [col,a,b]: {g!r}")
            col, a, b = int(g[0]), int(g[1]), int(g[2])
            if a == b:
                raise CircuitError(f"{source}: gate {i} self-loop q={a}")
            if not (0 <= a < n and 0 <= b < n):
                raise CircuitError(f"{source}: gate {i} qubits {a},{b} out of range [0,{n})")
            gates.append((col, a, b))

        # Reject qubit reuse in same column
        seen: dict[int, set[int]] = {}
        for col, a, b in gates:
            s = seen.setdefault(col, set())
            for q in (a, b):
                if q in s:
                    raise CircuitError(
                        f"{source}: column {col} reuses qubit q{q} (parallelism violation)"
                    )
                s.add(q)

        override = d.get("_params_override", {}) or {}
        if not isinstance(override, dict):
            raise CircuitError(f"{source}: _params_override must be a dict")

        # Sort by column then by first qubit for deterministic iteration
        gates.sort(key=lambda g: (g[0], g[1], g[2]))
        return cls(n_qubits=n, gates=tuple(gates), params_override=override)

    # ---------- accessors ----------

    def columns(self) -> Iterator[tuple[int, list[Gate]]]:
        """Yield ``(col_index, gates_in_that_column)`` sorted by column."""
        cur_col = None
        bucket: list[Gate] = []
        for g in self.gates:
            if cur_col is None or g[0] == cur_col:
                cur_col = g[0]
                bucket.append(g)
            else:
                yield cur_col, bucket
                cur_col = g[0]
                bucket = [g]
        if bucket:
            yield cur_col, bucket  # type: ignore[misc]

    @property
    def n_gates(self) -> int:
        return len(self.gates)

    @property
    def n_columns(self) -> int:
        return len({g[0] for g in self.gates})

    @property
    def column_range(self) -> tuple[int, int]:
        cols = [g[0] for g in self.gates]
        return (min(cols), max(cols)) if cols else (0, 0)

    def reverse(self) -> "Circuit":
        """Return a time-reversed circuit (for T4 property test).

        Columns are renumbered so the last column becomes 1.
        """
        if not self.gates:
            return self
        lo, hi = self.column_range
        new_gates = tuple(
            (hi - c + lo, a, b) for (c, a, b) in self.gates
        )
        # sort
        new_gates = tuple(sorted(new_gates, key=lambda g: (g[0], g[1], g[2])))
        return Circuit(n_qubits=self.n_qubits, gates=new_gates, params_override=self.params_override)
