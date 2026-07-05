"""Params loader.

Loads and validates transmon.json, ion.json, link.json and supports
per-fixture `_params_override` blocks (e.g. mosaic8_p sets transmon.qubits=4).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any


class ParamsError(ValueError):
    """Raised on malformed or missing parameter fields."""


@dataclass(frozen=True)
class Species:
    name: str
    gate_time_2q_ms: float
    error_2q: float
    T2_ms: float
    connectivity: str
    qubits: int

    @staticmethod
    def _required():
        return ("name", "gate_time_2q_ms", "error_2q", "T2_ms", "connectivity", "qubits")

    @classmethod
    def from_dict(cls, d: dict[str, Any], source: str) -> "Species":
        missing = [k for k in cls._required() if k not in d]
        if missing:
            raise ParamsError(f"{source}: missing fields {missing}")
        try:
            return cls(
                name=str(d["name"]),
                gate_time_2q_ms=float(d["gate_time_2q_ms"]),
                error_2q=float(d["error_2q"]),
                T2_ms=float(d["T2_ms"]),
                connectivity=str(d["connectivity"]),
                qubits=int(d["qubits"]),
            )
        except (TypeError, ValueError) as e:
            raise ParamsError(f"{source}: bad field type ({e})") from e


@dataclass(frozen=True)
class Link:
    epr_rate_hz: float
    link_fidelity: float
    teleport_local_ms: float
    classical_latency_ms: float
    comm_qubits_per_side: int

    @staticmethod
    def _required():
        return (
            "epr_rate_hz",
            "link_fidelity",
            "teleport_local_ms",
            "classical_latency_ms",
            "comm_qubits_per_side",
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any], source: str) -> "Link":
        missing = [k for k in cls._required() if k not in d]
        if missing:
            raise ParamsError(f"{source}: missing fields {missing}")
        try:
            return cls(
                epr_rate_hz=float(d["epr_rate_hz"]),
                link_fidelity=float(d["link_fidelity"]),
                teleport_local_ms=float(d["teleport_local_ms"]),
                classical_latency_ms=float(d["classical_latency_ms"]),
                comm_qubits_per_side=int(d["comm_qubits_per_side"]),
            )
        except (TypeError, ValueError) as e:
            raise ParamsError(f"{source}: bad field type ({e})") from e


@dataclass(frozen=True)
class Params:
    transmon: Species
    ion: Species
    link: Link

    def species(self, tag: str) -> Species:
        if tag == "T":
            return self.transmon
        if tag == "I":
            return self.ion
        raise ParamsError(f"unknown species tag {tag!r} (expected 'T' or 'I')")


def load_params(directory: str | Path, overrides: dict[str, dict[str, Any]] | None = None) -> Params:
    """Load params from ``directory`` and optionally apply per-species overrides.

    ``overrides`` is a dict like ``{"transmon": {"qubits": 4}}`` and is used
    by circuits carrying a ``_params_override`` block.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise ParamsError(f"params directory not found: {directory}")

    def _load(name: str) -> dict[str, Any]:
        p = directory / name
        if not p.is_file():
            raise ParamsError(f"missing params file: {p}")
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError as e:
            raise ParamsError(f"{p}: invalid JSON ({e})") from e

    transmon_d = _load("transmon.json")
    ion_d = _load("ion.json")
    link_d = _load("link.json")

    overrides = overrides or {}
    if "transmon" in overrides:
        transmon_d = {**transmon_d, **overrides["transmon"]}
    if "ion" in overrides:
        ion_d = {**ion_d, **overrides["ion"]}
    if "link" in overrides:
        link_d = {**link_d, **overrides["link"]}

    transmon = Species.from_dict(transmon_d, "transmon.json")
    ion = Species.from_dict(ion_d, "ion.json")
    link = Link.from_dict(link_d, "link.json")

    if transmon.name != "transmon":
        raise ParamsError(f"transmon.json: name must be 'transmon' (got {transmon.name!r})")
    if ion.name != "ion":
        raise ParamsError(f"ion.json: name must be 'ion' (got {ion.name!r})")
    if not (0.0 <= link.link_fidelity <= 1.0):
        raise ParamsError(f"link.json: link_fidelity must be in [0,1] (got {link.link_fidelity})")
    if link.epr_rate_hz <= 0:
        raise ParamsError(f"link.json: epr_rate_hz must be > 0 (got {link.epr_rate_hz})")
    if link.comm_qubits_per_side <= 0:
        raise ParamsError(f"link.json: comm_qubits_per_side must be > 0")

    return Params(transmon=transmon, ion=ion, link=link)


def with_transmon(params: Params, **kwargs: Any) -> Params:
    """Return a new Params with the transmon species patched."""
    return replace(params, transmon=replace(params.transmon, **kwargs))
