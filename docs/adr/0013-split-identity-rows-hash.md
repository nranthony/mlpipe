# ADR-0013: Split identity — `rows_hash` beside `plan_hash`

- Status: Proposed
- Date: 2026-11-19
- Deciders: nanthony (to review on branch `work/0015-generic-experiments`), Claude

## Context

AGENTS.md: "If plan hashes differ, the comparison is invalid." The converse was
assumed but does not hold. `plan_hash` covers the group or era list and the CV
config, not which rows are in the folds. Reproduced in the 2026-11-19 audit: changing
Titanic's `clean.seed` gives a different train set and holdout under one plan hash.
The era formula is row-count-invariant on purpose and pinned by two tests, and the
recorded Numerai baseline cites it.

## Decision

1. `plan_hash` formulas do not change.
2. `FoldPlan.meta["rows_hash"]` is the sha256 of the row-order sequence that says
   which rows are in which fold: an optional `id_column` if configured, else the
   group column (group k-fold) or the era column (`cvplan`). With none it is `None`.
3. `eval_report`, `score_report` and the model bundle carry `rows_hash`.
4. Two runs are comparable only when `plan_hash` and `rows_hash` both match. A `None`
   `rows_hash` is reported as "row identity unverified", never as comparable.
   `mlpipe compare` applies this and names no winner otherwise.

## Consequences

- AGENTS.md's comparison rule cites both hashes.
- A row-level k-fold without an `id_column` cannot be verified; the Titanic example
  sets `cvplan.id_column: PassengerId`.
- The holdout's membership is still not covered (a different validation table under
  the same train rows). Follow-up, not in this ADR.

## Alternatives considered

- Folding row identity into `plan_hash`: breaks the pinned formula and makes the
  existing baseline incomparable although its rows are identical.
- Hashing the input table: changes whenever a feature is added, so "with and without
  the cluster feature" would never be comparable.
