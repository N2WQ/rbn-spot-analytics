# ADR-0002: Ingestion hot-path optimization with vectorized chunk filtering

- Status: Accepted
- Date: 2026-02-13

## Context

Large training runs spend substantial wall-clock time in CSV ingestion and per-row normalization.
The previous implementation in `rbn_train/io.py` processed every chunk row via `iterrows()` and
`normalize_spot`, which is robust but slow for 100k-row chunks.

We needed to improve throughput without regressing the memory-lifecycle work from ADR-0001.

## Decision

1. Keep chunked reading but switch whitespace-separated file parsing to pandas C engine
   (`sep='\\s+'`, `engine='c'`) for lower parser overhead.
2. Use vectorized pandas operations in `_process_chunk` for timestamp parsing, numeric conversion,
   string normalization, and filter-mask construction.
3. Materialize `Spot` objects only for rows that pass filters, using `itertuples()` instead of
   `iterrows()` for lower Python overhead.
4. Preserve a small-chunk fallback path (`< 5,000 rows`) that keeps row-wise handling to avoid
   vectorization overhead on tiny inputs.

## Alternatives considered

1. Keep purely row-wise parsing and only tune worker counts.
   - Pros: minimal code changes.
   - Cons: ingestion remains dominant bottleneck on large files.
2. Full streaming parser rewrite without pandas.
   - Pros: maximum control and potential performance.
   - Cons: higher implementation and correctness risk.
3. Aggressive multiprocessing in ingestion stage.
   - Pros: potential speedups.
   - Cons: higher memory pressure and serialization overhead for large chunks.

## Consequences

### Benefits

- Lower per-chunk Python overhead on large inputs.
- No intentional protocol/output contract changes.
- Compatible with the existing memory-bounding approach (chunked input + bounded object lifetimes).

### Risks

- Vectorized normalization path must remain behaviorally aligned with row-wise semantics.
- Tiny fixtures may see negligible gain due to process startup and non-ingestion overhead.

### Operational impact

- No operator configuration changes required.
- Throughput improvements are workload-size dependent and more visible on larger datasets.

## Links

- Code:
  - `rbn_train/io.py`
- Tests:
  - `tests/test_io.py`
- Decision index:
  - `docs/decision-log.md`
