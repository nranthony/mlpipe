# mlpipe — design reference

**Status of this document:** the design reference, not law. §0's decisions are
strong defaults that stand until an ADR (docs/adr/) changes them; §2's contracts
describe the current system and are kept true to the code; §8's landscape facts
are dated snapshots. Reality (code, tests, manifests) outranks this text — when
they disagree, fix the text.

A minimal, agent-legible MLOps pipeline for a personal repo. Mirrors the elegant core of
SageMaker Pipelines / Vertex AI (typed steps, content-hash caching, lineage records)
without the cloud plumbing. Everything local. A generic library that host repos install
from a pinned git tag (ADR-0005); Numerai is its real-data test harness
(`examples/numerai/`, pipeline `numerai-example`, ADR-0009), not its purpose and not a
tournament pipeline.

## 0. Decisions already made (do not relitigate without an ADR)

- **Orchestrator:** custom minimal core. No ZenML, no Kedro. Steps talk only to
  `RunContext`, which keeps a future ZenML shim cheap. Size is governed by
  test-enforced import and surface rules, plus a soft line-count signal on the
  orchestration modules (ADR-0004; this replaces the original 400/700 ceiling).
- **DataFrame engine:** Polars is the canonical in-memory type crossing step boundaries.
  Parquet is the canonical at-rest format (Numerai ships v5.x as parquet, int8).
  DuckDB is permitted *inside* a step for SQL-shaped work; DuckDB types never cross a
  step boundary. A NumPy array may also cross, where the data is not a table (windows,
  latents), as an `npy` artifact (ADR-0012); pandas, DuckDB and tensor types
  never cross.
- **Tracker:** MLflow 3.x local — SQLite backend, `./mlruns` artifacts. MLflow is an
  *index and viewing layer only*. The manifests + artifact store are the source of
  truth; losing MLflow must lose zero provenance.
- **Data versioning:** built-in content-addressed store. No DVC.
- **Config:** pydantic v2 models composed from YAML. Swappable slots are discriminated
  unions (e.g. a feature `transformer`) or, where hosts can plug in, a `kind` validated
  against a registry (`train.model.kind`: builtins plus the `mlpipe.backends` entry
  points). Validation errors must occur before any step runs. Every config model, step
  subtrees and their nested models included, subclasses `StrictConfig`
  (`extra="forbid"`): an unknown key fails validation instead of vanishing from the
  config and the signature. `Pipeline.run` refuses a step `config_model` that allows
  extras, and config for a step that declares no `config_model` at all. A step reads only its own subtree (plus the top-level location
  `download_dir`); anything it needs from another step arrives as an input artifact.
  `--set` values parse as JSON first, then YAML (YAML 1.1 reads `1e-05` as a string).
  A config is one subtree per step plus the top-level `PipelineConfig`
  (`core/config.py`: `tracker`, `tune`, `download_dir`, `pipeline`); any other top-level
  key is rejected. A module's training and serve lists share one config, so a `Pipeline`
  also accepts the subtrees of its `sibling_steps` (every step of the module it doesn't
  run) without validating them; they enter none of its signatures. Pipeline shape may
  follow config (ADR-0011): `build_steps` and `build_serve_steps` may take one
  argument, the raw config dict, and the CLI calls them with it (a zero-argument
  function is called as before). The top-level `pipeline` key (`dict`, default `{}`)
  carries the structure parameters they read (which branches, how many); a module's
  `PIPELINE_CONFIG` (a `StrictConfig` model) validates it, so `--set pipeline.brnaches=…`
  is an error, and a module whose `build_steps` takes no config argument rejects any
  `pipeline` key. The CLI
  applies `--set` before it builds the steps, the tracker and the tune settings, so
  `--set pipeline.*`, `--set tracker.*` and `--set tune.*` all take effect. A
  config-shaped module (one whose `build_steps` takes the argument) may not build every
  step its `DEFAULT_CONFIG` names, so the CLI accepts the subtrees named by
  `DEFAULT_CONFIG`'s non-top-level keys like a sibling's (the spare-step rule); a key in
  neither the built steps nor the defaults still fails validation. `tune` refuses a
  search-space key under `pipeline.`: structure is built once, before any trial. Because
  `pipeline.*` is outside every signature, it may reach a step only as its name, key
  map or constructor arguments, which are hashed (§1). Inputs that change
  over time are named in config (a round, a snapshot date), never discovered: a
  signature must be computable offline (ADR-0007). Top-level keys sit outside every signature, so nothing that changes a
  step's output may live there: seeds belong in the subtree of the step they affect.
- **Hardware:** 12 GB VRAM GPU, i9-11900K. TorchBackend centralizes device placement
  and memory guards. Flag any config that would exceed 12 GB.
- **No hosted/cloud storage of run data. Everything stays local.**

## 1. Core concepts

**Artifact** — any persisted output: a parquet table, a joblib'd transformer, a model
file, a fold plan, a metrics JSON. Addressed by the SHA-256 of its serialized bytes.
Stored at `store/<hash[:2]>/<hash>.<ext>`. Immutable, deduplicated. A file snapshot
(a download) is copied and hashed in one streamed pass, never read whole into memory
and never hard-linked (the source may be rewritten in place). The codecs, by extension:
`parquet` (polars), `joblib`, `json` (canonical), `html`, and `npy` (`np.save` with
`allow_pickle=False`: same array, same bytes; there is no `npz`, whose zip timestamps
would vary the hash). An output may carry a **kind** (ADR-0012): an advisory
string naming its shape (`ctx.put(..., kind=)`, held in `Artifact.meta["kind"]`).
`mlpipe.kinds` lists the vocabulary with one shape each (`table`, `records`, `predictions`,
`curves`, `importance`, `attribution`, `embedding`, `assignments`, `graph_nodes`,
`graph_edges`, `series`, `matrix`, `array`, `metrics`, `report`, `model`, `split`);
nothing checks a tag against its shape, and a host may use kinds of its own. Views
(§5) are chosen by kind.

**Step** — a named, pure function from named input artifacts to named output artifacts.
Declares `inputs: list[str]` and `outputs: list[str]` (artifact keys). Never touches the
filesystem, tracker SDK, or model libraries directly — only `RunContext`, which serves
declared inputs only (reading any other key raises). A step may be **bound**
(ADR-0011): `step.bound(name=…, keys={logical: actual})` returns a copy under
another name, so another config subtree and manifest name, and with a key map. The
step's code keeps using its own *logical* keys; `RunContext` translates them to the
*actual* registry keys on every `get`, `get_lazy`, `put`, `put_alias` and
`input_hashes`, and manifests, `Pipeline.run`'s `artifacts` and `describe` show actual
keys. `bound` raises `KeyError` for a key the step does not declare. This lets one
step class appear twice in a pipeline (`mlpipe.compose.branch`, §2).

**Signature** — hash over (step name, step code version, resolved config subtree for the
step, input artifact hashes keyed by logical key, `CORE_SIGNATURE_VERSION`, and, only
when non-empty, `params` and `bind`). `params` is the step instance's own attributes
(`Step.params()`: `vars(self)` minus `name`, `key_map` and any attribute whose name
starts with `_`, `None` dropped), so constructor arguments count as behaviour: scalars,
lists, tuples and dicts are hashed as given, a `Path` as its text, a module-level
function as `module:qualname`, and anything else (a lambda, a closure, an object)
raises `TypeError` when the signature is computed. State that is not behaviour (a
client, a cache, a handle) belongs in a `_private` attribute. `bind` is the
key map. A step with no instance state and no binding keeps its signature. A function
passed to the constructor, or nested in a list or dict parameter, also pulls its
defining module's source into the code closure, so editing its body moves the
signature. `canonical_json` writes sets as
sorted lists. Code version = hash of the step's source file **closure**:
its own module, every module under `mlpipe.steps.*` / `mlpipe.backends.*` — and, for a
host step, under the host's own top-level package — reachable from it by import, and
any module it resolves lazily and declares via `Step.code_deps` (the model backend for
the configured `kind`), closed over with that module's own package as first-party, so a
host backend's helpers count. `Step.code_roots` adds prefixes for code outside both
(e.g. `("shrec.",)` for a sibling library). Data files never reach a closure: a step
that depends on one takes it as a seeded artifact or a config value. Relative imports resolve against the importing module's
package, so they count the same as absolute ones. Code that runs from inside an artifact is a separate case: a
pickled model names its class, not its source, so `train` stores
`module_code_hash(backend)` and the module's name (`backend_module`) in the model
artifact. A predict-only backend edit then
moves the model's bytes, and every consumer that calls `predict` re-runs. Serving a
pinned bundle retrains nothing, so `PredictStep` instead refuses a model whose stored
backend hash differs from the hash of the code on disk for that module (retrain; a model
stored without `backend_module` falls back to its class's module), and refuses NaN
predictions. The closure is found by `find_spec` + `ast`
parsing, never by importing — a signature must be computable on a cache hit without
pulling in lightgbm or torch. `mlpipe.core.*` is deliberately **excluded**: it is the
orchestrator, not the computation, and including it would invalidate every artifact on
any core edit. Instead, a core edit that changes what a step computes (codecs, override
parsing, config normalisation) bumps `CORE_SIGNATURE_VERSION` by hand, and every
manifest records which mlpipe ran (`environment.mlpipe`).

**Caching** — before running a step, look up its signature in the manifest index. If a
manifest exists and all its output hashes are present in the store, skip and return the
cached outputs. This one mechanism provides: SageMaker-style step caching, iterate-on-
any-block (a plain `run` after a config change re-runs only the changed step and
downstream), and lineage. `--from X` is an *assertion*: every step upstream of X must
be a cache hit under the current config, or the run fails. It never serves outputs
that a different config produced.

**Run manifest** — one JSON file per step execution, append-only, in `manifests/`:
step name, signature, timestamps, status, the project's git commit (`Pipeline(project_root=…)`,
default the cwd), config hash and resolved config subtree, environment (the project's
lockfile + hash and `git_dirty`, Python version, platform, `mlpipe` version and source
commit, versions of key packages), input
hashes, output hashes, metrics summary, and the `run_id` shared by every manifest of
one `Pipeline.run` (in no signature); failed runs add `error` and `traceback`.
A manifest also records `kinds` (`{actual key: kind}` for outputs that have one; a cache
hit copies it from the record it reuses, and older manifests lack it). Every record
also carries `params` (the step's constructor parameters as hashed), `bind` (its key
map) and `pipeline` (the config's top-level structure dict), so a manifest alone says
how the step was built; a cache hit records the current step's values, which hashed to
the same signature. Older manifests lack these three. `index.jsonl`
appends are `flock`ed; `write()` first checks that the file ends in a newline and, if a
writer was killed mid-line, starts the new record on a fresh line so it is not merged
into the torn one. And `ManifestLog.entries()` reads incrementally: it keeps its
byte offset, parses only complete new lines, starts over if the file was replaced or
shrank, and skips an unparsable line with a warning instead of failing every lookup.
A step interrupted (Ctrl-C included) writes its `failed` manifest before the exception
propagates. Every output hash
appears as an input hash in some later manifest → the lineage graph is implicit and
walkable from any model back to raw data + config + commit.

**Comparability** (ADR-0013) — `plan_hash` covers the group or era list and the
CV config, not which rows are in the folds, so equal plan hashes do not prove equal
rows. Three hashes close that (`steps/identity.py`, all over row-order value sequences):

- `split_rows_hash`, recorded by the split step in `FoldPlan.meta` and its step meta: the
  `id_column` values if configured, else the group column (`GroupKFoldStep`) or the era
  column (`CVPlanStep`); `None` for a group k-fold with neither. An ingredient, not the
  comparison key. `id_column` is excluded from the hashed CV config, so `plan_hash`
  formulas are unchanged.
- `rows_hash`, computed by every step that scores out-of-fold predictions (`ScoreStep`
  and both evaluate steps) over the plan's `split_rows_hash` and every column of the
  scored table except `prediction`: row keys and targets in row order. Feature columns
  are not in it, so "with and without a feature" stays comparable; re-sampled or
  regenerated rows do not. A plan built over another row count than the table is refused.
- `holdout_hash`, added by the evaluate steps, which also score the full model on a
  holdout: its target and group or era column.

`eval_report`, `score_report` and the model bundle carry `rows_hash` beside `plan_hash`;
an evaluate step's report and the bundle also carry `holdout_hash`, and `register` and
`predict` log both. Runs (or arms) are comparable only if `plan_hash` and `rows_hash`
match and, where a holdout was scored, `holdout_hash` matches. A missing hash is "row
identity unverified", never comparable (`mlpipe compare`, §5). The hash depends on row
order: the same rows re-sorted read as not comparable. Comparable means the same rows,
targets and split, not that a difference exceeds noise. A plan pickled before the rename
holds `rows_hash` in the split's slot, which the scoring steps still read.

**Promotion** — accepting a run, only via `mlpipe promote <bundle-hash>` (ADR-0006):
moves the MLflow alias and writes the `baselines.yaml` slot `{pipeline: {alias: pin}}`
with the config each lineage step ran with, config/plan/bundle hashes, metrics and
commit. Other slots are left alone. `predict --alias` (default `champion`) serves the
pinned bundle. The next iteration cycle builds on the pinned baseline. A host that
promotes by its own gate keeps its record but should still leave a `promote` manifest
(`{"step": "promote", "status": "promoted", "inputs": {"model_bundle": <hash>}}`), or
pass that record to `gc --root-file`, so the champion's lineage stays a gc root.

## 2. Pipeline blocks (each = one Claude Code cycle)

| # | Block | Contract (inputs → outputs) | Notes |
|---|-------|------------------------------|-------|
| 1 | Ingest & snapshot | source config (`version`, `snapshot` date) → `raw_train`, `raw_validation`, `features_meta` | Reads `<download_dir>/<version>/<snapshot>/`; a missing folder is downloaded only when its date is today, so a folder never holds later bytes than its name. Freeze exact bytes, hash. Record dataset name/version/snapshot/size in the manifest. Live data is the serve list's job. The download folder may be shared: the example only adds paths to it. |
| 2 | Validate | raw tables → `validated_*` (zero-copy aliases) + `validation_report` | pandera schemas: columns, the configured era column, feature dtypes against an allow-list, per-dtype null bounds, era monotonicity, row counts vs previous snapshot. Hard gate — fail loud. The report holds content only; the previous row counts it compared against go in manifest meta. |
| 3 | Clean & transform | validated → `clean_table` + `clean_validation` + `serve_recipe` | Stateless only. `serve_recipe` (cleaner + source era column) is what serving replays on live rows; register takes it as an input. Renames the source's era column to the canonical `era` (v6.0: `date`) and drops `exclude_features`, so nothing downstream knows source names. Same input ⇒ same output. Polars exprs; validation cleaned with the same exprs so downstream skew checks have a target. |
| 4 | Feature engineering | clean → `feature_table` + `feature_validation` + `fitted_transformer` | Fitted transforms learn from train only and are **unsupervised**: `fit` sees the feature matrix, never the target. A target-aware transform (target encoding, supervised selection) fitted here would leak across CV folds, so it fits per fold inside the ModelBackend instead. The transformer is a versioned artifact that travels with the model; `feature_validation` is what the skew guard compares against. |
| 5 | Split / CV plan | feature table + cv config → `fold_plan` | Era-aware, purged, embargoed. Eras are sorted into time order (ISO dates and padded ids as strings, `(len, str)` for unpadded ids), never taken in row order. The plan is an artifact with its own hash; model comparisons must cite the same `plan_hash`, `rows_hash` and `holdout_hash` (§1, Comparability). This step records `split_rows_hash` and `n_rows` in `FoldPlan.meta`; an optional `id_column` (`CVConfig`, `GroupKFoldConfig`; one column, or a list for a composite key such as ticker + date) names the rows for it without entering `plan_hash`. `n_folds` is at least 2, and `CVPlanStep` refuses a plan with a fold whose train or validation side is empty (`check_folds`; purge and embargo can swallow a fold). The `FoldPlan` type is domain-free (`folds`, `plan_hash`, `group_column`, `meta`): era, purge and embargo are this step's semantics and travel in `meta`. Generic alternative for the same slot: `GroupKFoldStep` (`steps/groupcv.py`; a group never straddles a split; no group column = shuffled row k-fold). |
| 6 | Train & tune | features + fold_plan + model config → `model`, `oof_preds`, `train_history`, `feature_importance` | Via ModelBackend port. `model` is a `{full, fold_models}` bundle so stored state alone reproduces OOF (5x size, no retraining needed for audit). A backend with the optional CurveBackend members (ADR-0010) gets each fold's validation rows as an eval set: its per-iteration history (`fold, iteration, split, metric, value`) and gain importances (per fold model and full) are artifacts, and the curves also go to the tracker step-indexed. Other backends give empty frames. A backend that returns NaN for a row it was asked to predict fails the step (`steps/guards.py`); only rows no fold validates (a purged plan) stay NaN in `oof_preds`. The model artifact also stores `backend_module`, the registered module its `backend_code` hash covers. `oof_preds` is the `predictions` shape (group column, `prediction`, then the target). LightGBM early-stopping parameters (`early_stopping_round` and its aliases) are rejected: the eval set is the fold's own validation rows, so stopping on it would pick the round count on the rows the OOF score is computed on; set `n_estimators`. Optuna via `mlpipe tune`. |
| 7 | Evaluate | model + oof_preds + fold_plan + feature_validation → `eval_report` + `eval_chart` (metrics JSON + standalone plotly HTML) | Era-wise corr, sharpe, drawdown, feature exposure — for OOF (`mean_corr`, …) and for the full model on the validation holdout (`val_mean_corr`, …), side by side. Eras with unresolved targets are skipped, and so are the first `purge_eras` validation eras, whose labels overlap the full model's last train eras (`val_skipped_eras` in the report). The per-era scorer is configured by import path (`evaluate.scorer: "pkg.mod:fn"`, declared via `code_deps`); the step default is rank-Pearson, the Numerai example uses a `numerai_corr` port. Both evaluate steps put `rows_hash` (over the scored OOF table, §1) and `holdout_hash` (the holdout's target and group or era) beside `plan_hash` in the report and log them, refuse a plan built over another row count, and raise on NaN holdout predictions. Payout-accurate scoring (NCORR, MMC) is the host's job. A host's frozen holdout must never be the input of a cached step: every run would spend it. Log metrics to MLflow. Generic alternative for the same slot: `TabularEvalStep` (`task: regression` → rmse, mae, r2, corr; `task: binary` → roc_auc, pr_auc, log_loss, brier, accuracy, which need probabilities, so use a classifier backend such as `lightgbm_binary` whose `predict` returns P(y=1)). `TabularEvalStep` also reads `train_history` and `feature_importance` and writes an `eval_chart` (ROC, PR, calibration, confusion / predicted-vs-actual, curves, importance) and a `curves` summary (best vs final iteration per metric) in the report. Generic `ProfileStep` (`steps/profile.py`, ADR-0010): `clean_table` → `data_profile` + `profile_chart`; nothing consumes it, so it never invalidates training. |
| 8 | Register & package | model + transformer + eval → `model_bundle` | The bundle holds model + fitted transformer + feature list + plan hash, `rows_hash` and `holdout_hash` (absent from a report written before ADR-0013, then `None`), plus the serving recipe when the pipeline declares one (`RegisterStep(recipe="serve_recipe")`: Numerai's clean emits the fill and source era column as an artifact). Registry versions are created only by `mlpipe promote` (ADR-0006). |

**Generic steps and composition (ADR-0011/0012).** Beyond the slots above,
`steps/` holds generic steps that read and write the kinds of §1, so they work on any
pipeline that emits the shapes. Each reads its config subtree under its (possibly
bound) name.

- `ScoreStep` (`steps/score.py`): `predictions` + `fold_plan` → `score_report` (kind
  `metrics`: `metrics`, `plan_hash`, `rows_hash`, `task`, `target`). It needs no model,
  so it scores a blend or a host model's output. Config: `task` (`regression` or
  `binary`), `target` (default: the column after `prediction`). Rows with a NaN
  prediction are dropped; a plan built over another row count than the table, or one that
  indexes past its rows, raises. `rows_hash` is computed here from the table, not copied
  from the plan (§1).
- `BlendStep(sources=[keys])` (`steps/blend.py`): two or more `predictions` tables →
  `blend_preds`, the weighted mean of `prediction` (config `weights`, default equal,
  normalised). It refuses sources whose row count, id columns or target differ; a row
  any weighted source left NaN stays NaN, and a source with weight 0 takes no part. `sources` are constructor state, so they are in the
  signature and are the step's inputs.
- `ClusterStep` (`steps/cluster.py`): `feature_table` + `feature_validation` →
  `clustered_table`, `clustered_validation` (each plus an Int32 `feature_cluster`),
  `cluster_assignments` (kind `assignments`: `id_columns`, then `cluster`) and
  `fitted_clusterer`. k-means (scikit-learn) is fitted on the train table only, once, not
  per fold: unsupervised, so no label leaks, but fold validation rows were seen. Config:
  `k`, `seed`, `scale`, `n_init`, `id_columns`. Nulls or NaN in a feature raise.
- `ExplainStep` (`steps/explain.py`): `model` + `feature_validation` → `attributions`
  (kind `attribution`: `feature`, `mean_abs`, `mean` of the backend's contributions, in
  raw-score space). Needs a backend with `contributions`. `EmbedStep`
  (`steps/embed.py`): the same inputs → `embeddings` (kind `embedding`: the non-feature
  columns, then `e0…`). Needs a backend with `embed`. Both sample at most `max_rows`
  rows by `seed`; a backend without the capability raises a `TypeError` naming it.
- `mlpipe.compose.branch(steps, label, shared=())` (`compose.py`) binds each step to
  `<name>_<label>` and every key produced inside the list, except `shared`, to
  `<key>_<label>`, along with the list's own reads of it. Keys produced outside the list
  (the common upstream) stay as they are. Each branch caches and is configured on its own.
  `branch` raises if a step reads a key that a later step in the list produces (it would
  be renamed to a key nothing has produced yet); put the producer first.

**Series, graph and latent steps (work/0016; optional packages in ADR-0014).** The same
port and the same verbs carry three more families, with no change to `core/`:

- *A sequence is a window row.* `WindowStep` (`steps/series.py`) turns a series table
  into `feature_table`/`feature_validation` with lag columns `feature_<c>__t-<k>`
  (time-major, oldest first; `backends/sequence.py` owns the naming), an order column,
  `block` (windows never cross one; it is the fold plan's group column), `step` and the
  target at `horizon`. Validation is the last blocks. `MinGRUBackend` (kind `mingru`)
  reads the layout from the column names, so TrainStep, ScoreStep and BlendStep are
  unchanged. `WaveletStep(levels=L)` emits `band_d1…dL`, `band_aL` and `wavelet_energy`
  from a causal (trailing, à trous) filter bank: a coefficient at t uses samples ≤ t.
  Haar is built in; other filters come from PyWavelets. `decimate` keeps each band at
  its own resolution, and such bands are scored on different rows (not comparable).
- *Panels (work/0017).* `entity_column` on `WaveletStep`, `WindowStep` and `LatentStep`
  makes each of them work per entity on a table keyed `(entity, t)` (stocks, sensors,
  patients). Filters and windows never read another entity's rows. Entities may have
  absent dates: the step is one spacing for the whole table, a window or coefficient
  exists only when every row it reads is present at its exact time, and nothing is
  interpolated or filled. Blocks are in time and shared by all entities, so a group
  k-fold on `block` splits the whole panel in time. Narrow dtypes are kept (Int8 lag
  columns stay Int8). Without `entity_column` nothing changes.
- *Latent inspection.* `LatentStep` (`steps/latent.py`) needs a backend with `latent`
  and `saliency` (minGRU) and emits `latent` (embedding), `latent_timeline` (principal
  components, `speed`, prediction, target over time), `saliency_timeline`
  (|gradient × input| attributed to absolute time), `saliency_lags` and `key_moments`
  (kind `records`: the top times by robust z-score of speed and of saliency).
- *Graphs.* `GraphStep` (`steps/graph.py`) builds a row graph from the features:
  `fuzzy` (UMAP's smooth-kNN memberships and fuzzy union over exact neighbours), `knn`,
  or `umap-learn` (the library's own construction); edges carry `weight` and
  `distance`. `SpectralEmbedStep` appends Laplacian-eigenmap coordinates as features.
  `GraphTrainStep` (`steps/graph_train.py`) trains a node model through the optional
  backend capability `fit_graph`/`predict_graph`/`embed_graph` (`graph_sage`: message
  passing; `graph_cheb`: a Chebyshev spectral filter; `node_features=false` learns an
  embedding per node instead of reading features) and emits TrainStep's `oof_preds`
  shape, so scoring and comparison are unchanged. All three are transductive: every
  row's features shape the graph, no non-train label enters a loss, and such a model
  cannot be served by `predict`.
- *Association.* `AssociateStep` (`steps/associate.py`) clusters the columns of a
  series table (or a precomputed similarity matrix) by average linkage.

`demo-series` and `demo-graph` are the worked examples. A step that has no split
(unsupervised) logs metrics without a `plan_hash`; `compare` shows such arms side by
side, verdict "not comparable", and names no best.

The builtin pipeline `demo-branches` (`steps/demo_branches.py`) is the worked example: the
`demo-tabular` customers feed one fold plan, then a `plain` branch (`train_plain`,
`score_plain`) and a `clustered` branch (`cluster_clustered`, `train_clustered` reading
`clustered_table`, `score_clustered`, `explain_clustered`); with both, a `blend` and a
`score_blend` follow. `pipeline.branches` picks the branches (the module's `PIPELINE_CONFIG` validates it);
every score reads the one `fold_plan` and scores the same rows, so all cite one
`plan_hash` and `rows_hash`. Changing `train_plain` re-runs
that branch and the blend only.

**Serving (ADR-0007)** is a second step list in the same module and manifest log:
`build_serve_steps()` returns a source step (no inputs, one output), checks, and a
`PredictStep` last. Numerai: `ingest_live` (round named in config; fetched into
`<version>/live/<round>/live.parquet` with numerapi's `round_num`; the live date must
fall within `max_age_days` before the round's open time, checked on the downloaded
file before it is renamed into place) → `validate_live` (the bundle's features,
dtypes, null bounds) → `predict` (`PredictStep(frame_key="validated_live",
prepare=serve.prepare)`: the cleaner's fill, ids `numerai_ticker` + `era`).
Titanic: `ingest_test` (a second `IngestFileStep`, Kaggle `test.csv` pinned by sha256)
→ `predict` (`prepare` reuses clean's `features`, so no label is needed; `finish`
thresholds P(Survived) at 0.5 into a `PassengerId, Survived` 0/1 frame).

The stateless/stateful boundary between blocks 3 and 4 is deliberate: block 3 caches on
content alone; block 4 produces fitted state that must be versioned with the model.

## 3. Class architecture (ports and adapters)

One ABC, three ports, composition everywhere else. See `src/mlpipe/core/interfaces.py`
for the authoritative signatures. Summary:

- `Step` (ABC): `name`, `inputs`, `outputs`, `key_map`, `bound(name, keys)`,
  `actual(key)`, `params()`, `code_deps(cfg)`, `signature(ctx) -> str`,
  `run(ctx) -> StepResult`.
- `RunContext`: the only door steps have to the outside world. The whole step-facing
  surface is declared (abstract) in `interfaces.py` and a test holds steps to it:
  `config`; inputs `get`, `get_lazy`, `input_hashes`, `previous`; outputs
  `put(obj, key, *, ext="parquet", kind=None)`, `put_alias` (carries the source's kind);
  records `log_metric`, `log_meta`, `log_curve` (tracker only: the step also puts the
  series as an artifact, ADR-0010). Every key a step passes is its own logical key
  (§1).
- `ArtifactStore` (port): `save`, `load`, `exists`. Impl: `LocalCasStore`.
- `Tracker` (port): `start_run(manifest)`, `log_metrics`, `register_model`, and the
  ADR-0010 views `log_curve(name, values)` and `log_artifact(artifact)`: after a step
  succeeds the pipeline hands it every `.html`/`.json` output. A tracker without them
  still works (curves fall back to step-indexed `log_metrics`). Also optional:
  `start_pipeline`/`end_pipeline` bracket each pipeline run and `log_cached(manifest)`
  reports a cache hit (ADR-0010 addendum). Impl: `MlflowTracker` (a parent run per
  pipeline run, a child per step, cached ones linking the run that executed them;
  `mlpipe.*` tags; the step's config subtree as `cfg.*` params). Must be a thin view —
  no logic lives here. Every tracker call a run makes (`log_metric`, `log_curve`,
  `start_run`, `end_run`, `log_artifact`, `log_cached`, `start_pipeline`,
  `end_pipeline`) goes through `call_tracker`: an exception is warned about and never
  aborts the run or costs a manifest. (`promote` calls `register_model` and `set_alias`
  directly.)
- `ModelBackend` (port): `fit(X, y, params)`, `predict(X)`. Optional richer protocol
  `CurveBackend` (ADR-0010): `fit(..., eval_set=None)`, `history()`,
  `feature_importance()`; the train step detects it by `history`. Two further optional
  capabilities, found by attribute and not part of the Protocol: `contributions(X) ->
  np.ndarray` (rows x features + 1 bias column, raw-score space; the LightGBM backends,
  used by `ExplainStep`) and `embed(X) -> np.ndarray` (rows x last hidden width; the
  torch MLP, used by `EmbedStep`). A step that needs one raises a `TypeError` naming the
  backend if it is absent. The torch backend raises on nulls or NaN in `X`; LightGBM
  handles nulls itself.
  Impls: `LightGBMBackend`, `LightGBMBinaryBackend`, `TorchMLPBackend`. The train step
  owns the fold loop, so backends never see a `FoldPlan`, and it persists the fitted
  backend object itself (joblib, via the store), so an adapter must be picklable and
  has no save/load. Signatures may only mention *our* types (polars.DataFrame, numpy,
  Path).
- `FoldPlan` (data type, kept in core): `folds`, `plan_hash`, `group_column`, `meta`.
  It is the contract between the CV, train and evaluate steps, and the carrier of the
  plan-hash comparability rule, which is generic to any CV pipeline. If `torch.Tensor` appears in the
  interface, the port is broken.
- `Pipeline`: ordered steps (plus `sibling_steps`, names whose config subtrees it
  accepts), `run(from_step, to_step, overrides, tag, seeds)`, `span(from, to)`,
  `resolved_config(overrides)` (validation only, before anything runs), `lineage(hash)`.
  Construction raises `ValueError` for two steps with one name, or two steps producing
  one actual key (`check_steps`, also run by `mlpipe describe`, which creates no log); `span` (called by `run`) raises for an unknown `--from`/`--to` or a
  `--from` after `--to`, and the CLI turns that into a usage error.

Rules: no inheritance deeper than Step → ConcreteStep. Fitted transforms use the
sklearn fit/transform protocol — accept anything sklearn-compatible, don't invent a
protocol. Plotting/metrics hide behind plain functions, not classes.

## 4. Swappability tiers (governs how each module is wrapped)

- **Trivial (function):** plotting (plotly ⇄ matplotlib), metrics, report rendering.
- **Cheap (borrowed sklearn protocol):** scalers, encoders, imputers, splitters.
- **Adapter (port):** model families — GBM / Torch / sklearn via ModelBackend.
- **Pick-once (boundary-wrapped):** DataFrame engine (Polars; Parquet keeps the at-rest
  format engine-neutral). Tracker (demoted to a view, so swappable to Aim later).
- **Keep-tiny (effectively unswappable):** the core itself. Boundary enforced by tests
  (ADR-0004).

## 5. Agent surface

- **Write path:** one CLI verb.
  `mlpipe run --pipeline <name> --from <block> --to <block> --set key=value ... --tag <exp>`
  Every agent action is a shell command that lands in the manifest. `--pipeline` is
  required on every verb but `gc`: the CLI is domain-free and has no default pipeline.
  Its value is a registered name (builtin or entry point) or a dotted module path
  importable from the working directory that defines `build_steps` (§7), e.g.
  `--pipeline experiments.cluster_ablation`. An unknown name's error lists the
  registered names and states the module-path form.
- **Serving:** `mlpipe predict --pipeline <name> [--bundle <hash> | --alias <slot>]
  [--set <source>.<key>=…] [--input <parquet>] [--tag <t>] [--out <path>]` runs the
  module's serve steps (§2) with the bundle, its `model` and its `fitted_transformer`
  seeded, into the same manifest log (no tracker), and copies the `predictions`
  artifact to `--out`. Numerai: `--set ingest_live.round=N` (required; mlpipe never
  asks what round is current). `--input` replaces the source step with a snapshot of
  the file and writes an `input` record naming it, so lineage doesn't stop at a bare
  hash. A module without `build_serve_steps()` is served by `PredictStep()` alone and
  needs `--input`; its default prepare selects the bundle's features and `id_columns`
  (`register.id_columns`). The old `serve_input`/`prepare` module hooks are refused
  (ADR-0007). Output: ids + `prediction`, unless the PredictStep has a `finish(scored,
  bundle)` hook (a module-level function, in the signature like `prepare`; one row per
  scored row), e.g. Titanic's threshold into `PassengerId, Survived`. `predict` seeds and
  reads the keys the (possibly bound) `PredictStep` actually uses. `promote` guards its
  tracker calls: a tracker that fails to build or answer warns and leaves
  `registry_version` null; the `baselines.yaml` pin and the manifest are still written.
- **Store hygiene:** `mlpipe gc --dry-run [--keep-days 30] [--root-file <path>]` lists
  store files that no pinned, promoted or root-file bundle's lineage, and no manifest
  from the window, reaches. A root file is any text naming 64-hex hashes. It
  reads every pipeline's manifests (the store is shared) and never deletes; removing
  the listed files is a human step.
- **Read path:** manifests (grep-able JSON), MLflow UI + MLflow MCP server for run
  comparison (scalar metrics, step-indexed training curves, `cfg.*` params, and each
  run's HTML/JSON outputs as artifacts). `mlpipe show --pipeline <name> [--step S]
  [--json]` maps each step's latest completed manifest to its outputs' store files,
  read-only. **Agent reports** (ADR-0010) are scripts in gitignored
  `reports/<pipeline>/<date>-<slug>.py` that load those files and call
  `mlpipe.report.write_report`; the page lists every hash it read, and reports never
  write to `store/` or `manifests/`. Procedure: the `report` skill.
- **Experiments (ADR-0011/0012/0013).** Read-only verbs that find, compare
  and draw runs without a hand-written script. A *run* is every manifest sharing a
  `run_id`; a step's effective record is its last completed one, so a cache hit reads
  like the execution it reused. Manifests without a `run_id` (logs before run
  grouping) and `promote` records are skipped and counted. A run selector is a tag
  (exact; the newest run wins when several share it, with a note on stderr) or a
  `run_id` prefix (ambiguous is an error).
  - `mlpipe run … [--json]` prints one line per step and a summary line
    `run <run_id[:8]> tag=<tag|-> : N steps (S success, C cached)`; `--json` prints
    `{run_id, tag, steps: [{step, status, signature, outputs, metrics}]}` with full hashes.
  - `mlpipe describe --pipeline <p> [--config f] [--set k=v] [--json]`: the steps in
    order with their *actual* input and output keys (and `key_map` when bound), each
    step's config JSON schema and `effective_config` (that subtree validated by the
    step's model: the value the step runs with), the serve steps (`default_serve_step`
    marks the `PredictStep` a module without `build_serve_steps` gets), and the config the
    steps were built from. It runs the duplicate-name and duplicate-key checks, so a
    shape `run` would refuse fails here.
  - `mlpipe runs --pipeline <p> [--limit N] [--json]`: one row per run, newest first:
    time, tag, step counts (`success`, `cached`, `failed`), metrics, `plan_hash`,
    `rows_hash`, `holdout_hash`, and `mixed` when a run's steps disagree on a hash.
  - `mlpipe show --pipeline <p> --run <id|tag> [--config f] [--set k=v]`: `show` for
    that run's steps instead of each step's latest. `--config`/`--set` build the
    pipeline as `run` would; they only change the step order of a config-shaped pipeline.
  - `mlpipe compare --pipeline <p> --runs a,b[,…] [--out page.html] [--json]`: metrics
    side by side, each run's hashes, and a verdict: `comparable` (`plan_hash` and
    `rows_hash`, and `holdout_hash` where a run has one, match in every run), `row
    identity unverified` (a hash is missing) or `not comparable` (a hash differs, a run
    has no `plan_hash`, or its steps disagree). Only a `comparable` verdict yields `best`
    (metric to run), and then not for a metric of unknown direction (neither list in
    `steps/charts.py` `metric_direction` names it, or both do), a NaN or missing value, a
    count-like metric or a tie. What differs: `config_diff` (config keys, `params`,
    `bind` and `pipeline` values that differ, `steps_only_in` for steps not in every
    run) and `steps_differ`, "steps whose computation differs" with a cause per step
    (`config`, `params/keys`, `inputs`, or `code` when none of those explains the
    signature); a `code` cause prints a warning that the code changed, since the verdict
    is about the data, not the method. With ONE run, `--runs X` compares that run's
    scoring steps (a step whose meta has a `plan_hash` and logged metrics) as arms,
    labelled by step name, under the same verdict and best rules; the config lists are
    empty then. It reports and exits 0; it does not gate. A metric keeps its plain name
    unless two steps log it, then each is `<step>.<metric>`.
  - `mlpipe view --pipeline <p> [--runs …] [--key K] [--color col] [--out page.html]`:
    renders every kind-tagged output of the chosen runs (default: the newest) with the
    view for its kind (`mlpipe.views.VIEWS`: `predictions`, `curves`, `importance`,
    `attribution`, `embedding` (2-D PCA, coloured by any column), `assignments`,
    `graph_edges`, `series`, `matrix`, `metrics`), overlaying runs where that fits and
    several outputs of one kind (one per branch) in one view, labelled by output key.
    Kinds without a view, and artifacts a view cannot read, are listed on the page under
    "Not drawn". Frames are sampled with a fixed seed (at most 5000 points per trace),
    and a parquet artifact of more than 500,000 rows is read as an even thinning (one
    row in n, lazily; the section note says so), never whole. `peek` scans a table and
    reads only the rows and columns it prints. The page lists every hash it read and, for several
    runs, the verdict. It writes only the page (default
    `reports/<pipeline>/<date>-view-<run>.html`).

  The `experiment` skill is the procedure: hypothesis, a pipeline module built from the
  generic steps (§2), run, compare, view.
- Config typos must die at pydantic validation, not at hour six of training.
- **Smoke runs** prove plumbing, not model quality: `--set clean.era_slice.n=100` (plus
  a small `feature_set`, few folds and few trees), always with `--tag smoke`. A slice
  changes the plan hash, so a smoke run is never comparable with a full run.

## 6. Build order (cycles)

0. **Spine**: Artifact, LocalCasStore, manifest writer, signature hashing, cache
   hit/miss logic. Unit tests proving: identical config+inputs ⇒ cache hit; any bit
   change in config, code, or inputs ⇒ miss. Nothing else starts until these pass.
1. Ingest & snapshot. 2. Validate. 3. Clean. 4. Features. 5. CV plan.
6. Train (LightGBM only). 7. Evaluate + MLflow wiring. 
8. Second backend (Torch) — the test that proves the ModelBackend port is real.
   Optionally: throwaway ZenML shim spike to verify the orchestrator exit door.
9. Tune (Optuna). 10. Register & package.

Each cycle's goal file is in `goals/`. A cycle is done when its acceptance tests pass
and the block can be iterated via the CLI with upstream served from cache.

## 7. Distribution: library first, scaffolding template later (ADR-0005)

The engine (`core/`, `cli.py`, generic backends and trackers behind extras) ships as
this repo's `mlpipe` distribution. Host repos pin it to a git tag and get fixes as
version bumps, not merges. Host pipelines and backends register through entry points
(`mlpipe.plugins`):

```toml
[project.entry-points."mlpipe.pipelines"]
myproj = "myproj.pipeline"             # build_steps(), DEFAULT_CONFIG, optional build_serve_steps()
[project.entry-points."mlpipe.backends"]
xgboost = "myproj.backends:XGBBackend"  # a ModelBackend class
```

A name claimed twice is an error. Entry points come from installed metadata, so they
appear after the host package is (re)installed. A pipeline need not be installed at all
(ADR-0011): `--pipeline` resolves a registered name first, else a dotted module
path importable from the working directory that defines `build_steps` (the cwd is appended to
`sys.path`, so a stray `polars.py` there cannot shadow a library). The manifest log directory is the name as given
(`manifests/experiments.cluster_ablation`). A step class defined there is
hashed by the usual closure (its module and the host package's imports, §1), which
needs an importable name, so a file path is not accepted; the pipeline function's own
edits reach a signature only through step names, key maps and constructor parameters.
It is code run from the working directory, with the trust of running a script
there. Before the first tag:

- the core is domain-neutral: no era concepts in ports, and the import boundary is
  test-enforced;
- the Numerai pipeline lives in `mlpipe.examples.numerai` (done; inside the wheel as a
  builtin pipeline rather than a separate package, decision 2026-10-21, so it runs
  without a reinstall). It is registered as `numerai-example`, so a host's own
  `numerai` pipeline name stays free (ADR-0009);
- a second, non-Numerai pipeline passes (done: builtin `demo-tabular`,
  `mlpipe.steps.demo_tabular`, grouped customer data, regression and binary). The CLI
  tests for register, promote, tune, predict and lineage run on it. A small real-data
  harness, `titanic-example` (`mlpipe.examples.titanic`, Kaggle `train.csv` via the
  generic `IngestFileStep`, which pins each file's sha256), runs in seconds and is where
  the viewing surfaces are tried (work/0013). Its serve path scores Kaggle's unlabeled
  `test.csv` into a submission-shaped `PassengerId, Survived` frame, the generic
  serve contract on a second domain.

The Copier template (ADR-0008; `copier.yml` + `template/`) carries **scaffolding
only**. It renders:
- agent docs: an `AGENTS.md` with a managed section, the `CLAUDE.md` stub and a
  `/template-sync` skill;
- the ADR and `work/` conventions, `DESIGN.md` and `goals/STATUS.md` skeletons;
- a `pyproject.toml` that pins mlpipe to the template's own tag and registers the
  pipeline entry point;
- one sample `StrictConfig` step, and a CLI smoke test that checks a cache hit.

Rendering runs no code. A host takes a new tag with `copier update` (the
`/template-sync` skill), which follows its zones. `tests/test_template.py` renders a
tagged copy and runs the rendered smoke test.

## 8. Known landscape facts (as of Aug 2026, verified)

- Numerai data (2026-10-20): **v6.0** is the only version still serving `train.parquet`.
  v5.0–v5.3 serve only `live.parquet` and `features.json`. In v6.0 the era column is
  `date` (weekly ISO; 835 train dates, 2003–2018; validation 2019 to the present, incl.
  `test` rows with null target). Features: 1017 Int8 + 22 Float32 factors (sparse,
  ≤7.1% null) + 1 String (`feature_country`, in every named set). Rows also carry
  `numerai_ticker`. Pull via numerapi. (Aug 2026: v5.2, all-int8, `era`.)
  Live (2026-10-23, checked host-side): `download_dataset(..., round_num=N)` serves a
  past round's `live.parquet` (round 1378, fetched during round 1383: one `date`,
  `2026-10-15`), so a backfill can be rebuilt. Rounds 1378 and 1384 (2026-10-26):
  the live `date` is the day before the round's `openTime` (Sat ~12:00 UTC), well
  inside `ingest_live`'s 7-day window.
- W&B self-hosting is enterprise-only → not usable under the local-only constraint.
- Neptune: acquired by OpenAI, public service winding down → off the table.
- MLflow: open source, Linux Foundation; local SQLite + ./mlruns works fine; its MCP
  server + official Claude Code skills exist. Compare-UI is weak beyond ~20 runs →
  generate plotly comparisons from the API when needed.
- Aim: viable self-hosted alternative UI if MLflow's comparison view chafes.
- DVC: skipped (acquisition/maintenance-risk signal; CAS store covers the need).
