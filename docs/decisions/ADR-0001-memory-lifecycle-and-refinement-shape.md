# ADR-0001: Memory lifecycle hardening and in-place truth refinement

- Status: Accepted
- Date: 2026-02-13

## Context

Large training runs (for example, 37 archive days totaling ~74.5M spots) failed with `MemoryError` during truth refinement.  
The previous pipeline retained multiple full object graphs simultaneously:

- `List[Spot]`
- `List[Cluster]`
- `List[LabeledCluster]`
- `List[FinalCluster]` (new wrapper list duplicating per-cluster references)

The failure occurred while appending `FinalCluster` objects, but the underlying issue was cumulative resident memory.

## Decision

1. Reduce per-object overhead in core pipeline data types by enabling `slots=True`.
2. Intern low-cardinality ingestion strings (`mode`, `band`, `skimmer`) after validation.
3. Enforce stage-boundary lifetime release in CLI orchestration (`del` + boundary `gc.collect()` only after last use).
4. Remove runtime dependency on `List[FinalCluster]` by assigning `true_call_final` in place on `LabeledCluster`.
   - `refine_truth*` now returns the same labeled list after assignment.
   - Downstream consumers (`confusion`, `reliability`, `band_priors`) read `true_call_final` from refined labeled clusters.

## Alternatives considered

1. Increase pagefile / RAM only.
   - Pros: zero code change.
   - Cons: does not fix unbounded in-process duplication and remains fragile at larger inputs.
2. Null out `Spot.timestamp` after clustering.
   - Pros: reduces per-spot memory.
   - Cons: mutates field contract mid-pipeline and is less robust than removing wrapper duplication.
3. Full streaming rewrite of pipeline stages.
   - Pros: best long-term memory scaling.
   - Cons: larger change surface and higher correctness risk for this iteration.

## Consequences

### Benefits

- Lower peak memory by reducing duplicate wrappers and per-instance metadata.
- Deterministic behavior preserved for refinement logic and downstream model generation.
- Better scalability on 32 GB hosts for multi-day archive runs.

### Risks

- Internal data-shape expectation changed from "final clusters list" to "labeled clusters with final truth field".
- Any external caller depending on `refine_truth*` returning `FinalCluster` objects must adapt.

### Operational impact

- No protocol, file-format, or operator-facing configuration changes.
- Runtime memory profile improves at high data volumes.

## Links

- Code:
  - `rbn_train/types.py`
  - `rbn_train/io.py`
  - `rbn_train/stability.py`
  - `rbn_train/confusion.py`
  - `rbn_train/reliability.py`
  - `rbn_train/band_priors.py`
  - `rbn_train/cli.py`
- Tests:
  - `tests/test_io.py`
  - `tests/test_stability.py`
  - `tests/test_types.py`
  - `tests/test_confusion.py`
- Decision index:
  - `docs/decision-log.md`
