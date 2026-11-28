# work/0017 notes: built differently from plan.md, and what the review changed

- **Target row.** The target is the entity's row exactly `horizon` steps after the
  window's end. A date absent strictly between the end and the target does not remove
  the window (plan.md P1 could be read as stricter). Nothing reads the absent date. If a
  host's target is a row-to-row change, the host must build it to be right across a gap.
- **`step` (added after review).** `wavelet.step` / `window.step` state a panel's spacing.
  Unset, it is inferred as the smallest spacing within an entity, and refused when fewer
  than half of the spacings equal it: one dense entity used to set the step for all and
  every other entity silently produced nothing.
- **One grid (added after review).** Every entity must sit on multiples of the step from
  the table's smallest order value. An entity half a step off used to round onto its
  neighbours' steps and receive targets at the wrong horizon.
- **Order values must be finite**; an infinite one used to be accepted.
- **Band dtypes.** Haar bands of Int8/Int16/UInt8/UInt16/Float32 sources are Float32
  (exact); any other wavelet's bands are Float64 (Float32 lost precision for db4).
- **`LatentStep` refuses a panel's window table without `entity_column`** (the order
  column repeats); it used to mix entities.
- **Decimation anchor** on a panel is the table's smallest order value plus the warm-up;
  `window.origin`, when unset, is the table's smallest order value.
- **`wavelet_energy` on a panel** pools within-entity variance.
- **CV margin for forward-looking labels** (docstring): `window.warmup` must also cover
  the label's own span H; a group k-fold on `block` has no purge or embargo.
- Composite key hash: values are hashed as text, so Int32 `1`, Int64 `1` and the string
  `"1"` hash alike (as for a single column, by design); null differs from `""`.
- Surface: `series_view` draws a panel as the mean over entities at each order value.
- Measured on a synthetic 7,000 x 1,200 x 16 Int8 panel (5.9M rows, 1% absent): WindowStep
  4.5 s, +1.6 GB; WaveletStep 10 s, +2.0 GB. Not run on real Numerai data.
- Pre-existing, not changed: a model artifact's pickle is not byte-stable between fresh
  runs (same signature, same predictions, different hash); `LocalCasStore._serialize`
  holds a parquet twice in memory while writing.
