# work/0017 — panel series, composite row identity, large-artifact reads

investigated-at: `main 4dfd044` (`v0.4.0`) — 2026-11-28. Branch `work/0017-panel-and-identity`.

The first real host (numerai, its `work/0018` §6) named three gaps in `v0.4.0`. The owner
is working with Numerai next and asked for them to be closed now. No new dependency, no
change in `core/`, nothing existing changes behaviour unless a new option is set.

## P1 — panel (per-entity) series: `steps/series.py`, `steps/latent.py`

Today `WaveletStep` and `WindowStep` take one series: one row per value of the order
column. A panel has one series per entity (a stock, a sensor, a patient), keyed
`(entity, t)`.

- `WaveletConfig.entity_column: str | None = None` and
  `WindowConfig.entity_column: str | None = None`. None: today's behaviour, byte for
  byte (existing tests pin it).
- With an entity column: rows are unique on `(entity, t)`; filters and windows are
  computed within an entity and never read another entity's rows; the entity column is
  carried into every output, directly after the order column.
- **Gaps are real time.** Entities need not share dates or be complete. The step (order
  spacing) is one value for the whole table: the smallest positive spacing, and every
  spacing in every entity must be a whole multiple of it, else refuse. A window is
  emitted only when all `seq_len` rows and the target row sit on consecutive steps
  (no absent date inside); nothing is interpolated or filled. A wavelet coefficient at
  `(entity, t)` exists only when every sample its filter reads is present at the exact
  lagged times; the per-entity warm-up restarts after a gap. Rows without a valid
  coefficient are dropped (as the warm-up rows are today).
- Blocks are in time (order units, shared `origin`), the same for every entity, so
  `GroupKFoldStep(group_column="block")` splits in time across the whole panel and the
  validation tables are the last blocks for every entity. An entity short of one
  window in a block simply contributes none.
- `decimate` on a panel keeps rows on the shared grid (`(t - origin) / step` a multiple
  of `2^j`), so entities stay aligned.
- **Dtypes and size.** Lag columns keep the source dtype when it is an integer or float
  type narrower than Float64 (Int8 stays Int8, Float32 stays Float32); the single-series
  path keeps emitting Float64 as today. No intermediate may be larger than a small
  multiple of the output. The meta records entities, rows and windows dropped for gaps.
- `LatentConfig.entity_column: str | None = None`: `speed` is the distance to the same
  entity's previous step (null otherwise); `latent`, `latent_timeline` and `key_moments`
  carry the entity column; `saliency_timeline` is per `(entity, t)`. Without it,
  unchanged.
- The minGRU backend needs no change (a window row is a window row).

Acceptance: (a) with `entity_column=None` every existing series test passes unchanged and
the demo-series outputs keep their hashes; (b) a panel of interleaved, shuffled entities
gives, per entity, exactly the rows the single-series step gives for that entity alone
(wavelet bands and windows; same origin, block size and step); (c) changing one entity's
values changes no other entity's outputs; (d) a missing date inside an entity removes
exactly the windows/coefficients that would read it, and nothing is filled; (e) Int8 in,
Int8 lag columns out; (f) a panel run end to end through the CLI: window → cvplan (block)
→ train (mingru) → score → latent, second run all cached.

## P2 — composite row identity: `steps/groupcv.py`, `steps/cvplan.py`, `steps/identity.py`

`id_column: str | list[str] | None`. A list names a row by several columns
(`["numerai_ticker", "date"]`). `split_rows_hash` for a list is the hash over the named
columns' value sequences, position-sensitive (so `[a, b]` and `[b, a]` differ) and
collision-safe between columns. A single string keeps today's hash exactly (a test pins
it). `plan_hash` is unaffected, as now.

## P3 — large artifacts: `cli.py` (`peek`, `view`), `views.py`

- `peek` on a parquet artifact scans it: row and column counts from the file's
  metadata, only the first `--rows` rows read. `--columns a,b` selects columns; more
  than 40 columns prints the first 40 and says how many were left out.
- `view` reads a parquet artifact of more than `views.MAX_ROWS_READ` (500,000) rows as
  an even thinning to at most that many rows, lazily, and says so in the section note
  ("every nth of N rows"). Metrics drawn from such a table are from the thinned rows and
  the note says that too. Smaller artifacts are read whole, as now.

## Validation

`uv run --no-sync pytest tests/ -q --basetemp=/root/.cache/mlpipe-pytest-<who>`;
`uv run --no-sync ruff check src tests experiments`. New tests in
`tests/test_work0017_panel.py` and `tests/test_work0017_identity_reads.py`.

## Not in scope

Numerai's own panel rules (missing-value codes, `min_obs`, channel compression) are host
code (numerai `work/0019`). A minGRU fit on millions of windows still makes one float64
copy of the window table; streaming it is a separate item.
