# work/0016 notes: what was built differently from plan.md

- `WindowStep.block_size` and `warmup` are in order-column units, with an `origin`, so
  blocks stay the same length in time across decimated bands and arms can be aligned.
  Validation is the last blocks (no gap needed: windows and targets never cross one).
- The wavelet detail band is `a_{j-1} - a_j` (for Haar this is the Haar high-pass); other
  wavelets read only `dec_lo`. Bands sum back to the signal exactly.
- minGRU's parallel form is an exact cumulative-decay form, used on CUDA only; the
  step-by-step loop is the CPU default. Default device is `cpu` (one config, one result).
- `saliency_timeline` is each lag's saliency relative to that lag's mean, averaged over
  the windows covering a time (the plan said "summed"; the review showed a sum ranks
  run edges low). `key_moments` has kind `records` (new) and a `rank` column.
- `GraphStep(geodesic=True)` and `AssociateStep(precomputed=True)` are constructor
  arguments because they change the step's declared outputs/inputs.
- `graph.k` counts neighbours besides the row itself (umap-learn's `n_neighbors = k+1`).
- Graph backends are regression only; ChebNet uses `lambda_max = 2`.
- `AssociateStep` defaults to the `feature_*` columns when the table has any.
- `SpectralEmbedStep` refuses a disconnected graph.
- Added beyond the plan: `mlpipe peek`; `compare`'s fallback to metric-logging steps
  when a run has no plan_hash at all; `views.PER_KEY`.
- shrec was exercised with `PYTHONPATH=/workspace/shrec/src` plus a scratch stub of
  `statsmodels.tsa.stattools` (shrec imports it at package import; nothing called it).
  That stub is not in the repo; installing statsmodels (ADR-0014) removes the need.
