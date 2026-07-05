# MOSAIC — Heterogeneous Quantum Compiler

MOSAIC compiles a quantum circuit into an execution plan across TWO simulated
machines (a fast noisy transmon chip and a slow clean ion trap), inserting
explicit MIGRATE / TELEGATE calls to move qubits and cross the link, and
produces a full cost ledger (time, fidelity, EPR pairs), rendered diagrams,
and a machine-checked proof that the compiled program computes the identical
quantum state.

**No hardware anywhere.** All machine specifics live in three JSON files in
`params/`. The runtime is a simulator kernel.

## Quickstart

```
pip install -e '.[dev]'
mosaic compile fixtures/normal10_long.json --objective mixed:30 --out out/
mosaic verify  out/program.json --circuit fixtures/normal10_long.json
mosaic sweep   fixtures/normal10_long.json --lambda 0.1:1000
mosaic serve                            # opens the local web UI
```

Outputs in `out/`:

| File          | Contents                                                             |
| ------------- | -------------------------------------------------------------------- |
| plan.json     | placement windows + per-qubit species assignment + optimizer cost    |
| program.json  | ISA stream (CX, MIGRATE, TELEGATE, HALT)                             |
| ledger.json   | time_ms, fidelity, epr_pairs, n_migrations, n_telegates              |
| diagram.svg   | heterogeneous plan diagram (colored per-qubit lanes)                 |
| report.md     | schedule + three-way comparison vs all-transmon and all-ion          |
| verify.txt    | PASS/FAIL statevector equivalence                                    |

## Inputs

- **Circuit** — `fixtures/*.json` or OpenQASM (2.0 or 3.0) via `--qasm`.
- **Params** — `params/transmon.json`, `params/ion.json`, `params/link.json`.
  The ONLY hardware surface. Edit to model different machines.
- **Objective** — `fidelity` | `time` | `mixed:LAMBDA` | `logical-spacetime`.

## How MOSAIC compiles

For every gate, MOSAIC decides — under the active objective — whether to run
it locally on either machine, migrate one operand across (1 EPR pair), or
execute it across the link with a single TELEGATE call (1 EPR pair). At
window boundaries, qubits are re-placed using furthest-next-use (Belady)
eviction. Machines run in parallel on disjoint qubits; MIGRATE / TELEGATE
are sync barriers.

Every compile is priced side-by-side against two baselines:

- **all-transmon** — every qubit pinned to transmon (infeasible when the
  register exceeds transmon capacity).
- **all-ion** — every qubit pinned to ion.

The dominance invariant asserts `cost(MOSAIC) <= min(all-T, all-I)` on every
fixture and objective; the test suite enforces this on 162 automated cells.
