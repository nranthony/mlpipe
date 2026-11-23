# ADR-0013: Comparability — `rows_hash` and `holdout_hash` beside `plan_hash`

- Status: Accepted (owner, 2026-11-23)
- Date: 2026-11-19
- Deciders: nanthony (to review on branch `work/0015-generic-experiments`), Claude

## Context

AGENTS.md: "If plan hashes differ, the comparison is invalid." The converse was
assumed but does not hold. `plan_hash` covers the group or era list and the CV
config, not which rows are in the folds. Reproduced in the 2026-11-19 audit: changing
Titanic's `clean.seed` gives a different train set and holdout under one plan hash.
The era formula is row-count-invariant on purpose and pinned by two tests, and the
recorded Numerai baseline cites it.

A first draft hashed the split's key column (group, era or an optional id column).
An independent review of the branch showed that is still too weak: regenerating the
data under the same keys (`demo-branches` with another `make.seed`) kept both hashes
equal. What has to match is what was scored.

## Decision

1. `plan_hash` formulas do not change.
2. The split step records `split_rows_hash` in `FoldPlan.meta`: the row-order
   sequence of an optional `id_column`, else the group or era column, else `None`.
   It is an ingredient, not the comparison key.
3. Every step that scores out-of-fold predictions (`ScoreStep`, both evaluate steps)
   computes `rows_hash` over the plan's `split_rows_hash` and every column of the
   scored table except `prediction` — so the row keys and the targets, in row order.
   Feature columns are not in it: "with and without a feature" stays comparable;
   different, re-sampled or regenerated rows do not.
4. The evaluate steps, which also score the full model on a holdout table, record
   `holdout_hash` over that table's target and group/era column.
5. Reports, the model bundle and step meta carry these hashes.
6. Runs or arms are comparable only when `plan_hash` and `rows_hash` match and, where
   a holdout was scored, `holdout_hash` matches. A missing hash is "identity
   unverified", never comparable. `mlpipe compare` applies this and names no best
   value otherwise.

## Consequences

- AGENTS.md's comparison rule cites the hashes and `mlpipe compare`.
- The hash depends on row order: the same rows re-sorted read as not comparable.
  That errs on the safe side.
- Comparable means "scored on the same rows and targets with the same split". It does
  not mean the difference is larger than noise; that judgement stays with the reader.

## Alternatives considered

- Folding row identity into `plan_hash`: breaks the pinned formula and makes the
  existing baseline incomparable although its rows are identical.
- Hashing the split step's input table: changes whenever a feature is added, so "with
  and without the cluster feature" would never be comparable.
- Hashing only the key column: the first draft; it cannot see regenerated data.
