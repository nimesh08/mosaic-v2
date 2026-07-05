"""Segmenter.

Baseline helper: cuts the circuit column stream into ``Segment``s where
every column shares the same ``klass`` (``local`` or ``long``). The rule for
the column class lives in :func:`mosaic.profiler.ColumnProfile.klass`
(``long`` if ``2*n_long >= n_gates``).

Used by the baseline planner to price forced-species (all-transmon,
all-ion) plans for the three-way comparison. The MOSAIC placement planner
does not consume segments — it operates on windows produced by the
partitioner.

Golden partition for ``normal10_long``:

    S1 cols 1-4  (11 gates, local)
    S2 col  5    ( 1 gate,  long)
    S3 cols 6-8  ( 6 gates, local)
    S4 cols 9-11 ( 3 gates, long)
    S5 cols 12-20 (19 gates, local)
    S6 cols 21-22 ( 2 gates, long)
    S7 col  23   ( 2 gates, local)
    S8 col  24   ( 1 gate,  long)
"""
from __future__ import annotations

from dataclasses import dataclass

from .circuit import Circuit, Gate
from .profiler import Profile, profile


@dataclass(frozen=True)
class Segment:
    idx: int
    cols: tuple[int, int]  # inclusive
    gates: tuple[Gate, ...]
    klass: str  # "local" | "long"

    @property
    def n_gates(self) -> int:
        return len(self.gates)


def segment(circuit: Circuit, prof: Profile | None = None) -> list[Segment]:
    """Return the segment list for ``circuit`` (§5 rule)."""
    if prof is None:
        prof = profile(circuit)
    if not prof.columns:
        return []

    segments: list[Segment] = []
    cur_klass = prof.columns[0].klass
    cur_lo = prof.columns[0].col
    cur_gates: list[Gate] = list(prof.columns[0].gates)

    for cp in prof.columns[1:]:
        if cp.klass == cur_klass:
            cur_gates.extend(cp.gates)
        else:
            segments.append(
                Segment(
                    idx=len(segments),
                    cols=(cur_lo, cur_gates[-1][0] if cur_gates else cur_lo),
                    gates=tuple(cur_gates),
                    klass=cur_klass,
                )
            )
            cur_klass = cp.klass
            cur_lo = cp.col
            cur_gates = list(cp.gates)

    # Close the last segment. Its hi is the last column represented.
    last_col = cur_gates[-1][0] if cur_gates else cur_lo
    segments.append(
        Segment(
            idx=len(segments),
            cols=(cur_lo, last_col),
            gates=tuple(cur_gates),
            klass=cur_klass,
        )
    )

    # Repair cols upper bound properly: use max col in gates
    fixed: list[Segment] = []
    for s in segments:
        if s.gates:
            hi = max(g[0] for g in s.gates)
        else:
            hi = s.cols[1]
        fixed.append(Segment(idx=s.idx, cols=(s.cols[0], hi), gates=s.gates, klass=s.klass))
    return fixed
