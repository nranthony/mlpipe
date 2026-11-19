# Notes: work/0015 implementation vs plan.md

Running notes, 2026-11-19. Each line is a place where the code on the branch differs
from, or adds to, `plan.md`, with the file it lives in. The docs (DESIGN.md, AGENTS.md,
`docs/adopting.md`, the two skills, STATUS) follow the code.

## Deviations and additions

- The empty-fold check is a helper, `check_folds(plan, cfg)`, that `CVPlanStep.run`
  calls after `build_plan`; `build_plan` stays computable for any config because a test
  pins a hash. `src/mlpipe/steps/cvplan.py`
- `GroupKFoldStep` has no empty-fold check; it keeps its earlier "N groups cannot fill K
  folds" error, and its `n_folds >= 2` bound predates this work. `src/mlpipe/steps/groupcv.py`
- `id_column` is excluded from the hashed CV config (`IDENTITY_KEYS`, defined in
  `groupcv.py`, imported by `cvplan.py`), so `plan_hash` does not move when one is set.
  `src/mlpipe/steps/groupcv.py`
- Split steps record `split_rows_hash` (plus `n_rows`) in `FoldPlan.meta`, not
  `rows_hash`; values are cast to strings and hashed as a chunked length-plus-text
  sequence (`sequence_hash`), so Int32 and Int64 keys hash alike. `CVPlanStep` falls back
  to the era sequence, so only a group k-fold with neither group nor `id_column` has
  `None`. `src/mlpipe/steps/identity.py`, `groupcv.py`, `cvplan.py`
- `rows_hash` is computed by the scoring steps (`ScoreStep`, both evaluate steps) over
  the plan's `split_rows_hash` and every non-`prediction` column of the scored table;
  the evaluate steps add `holdout_hash`; a plan built over another row count is
  refused. `compare` requires all three to match. ADR-0013 and plan.md say the split
  records `rows_hash`. `src/mlpipe/steps/identity.py`, `score.py`, `tabular_eval.py`,
  `src/mlpipe/examples/numerai/evaluate.py`
- `register` carries `holdout_hash` into the bundle and `predict` logs it. `register.py`
- The spare-step rule is not in the plan: a config-shaped module's `DEFAULT_CONFIG`
  keys are accepted as sibling subtrees, so a one-branch run does not reject the other
  branch's defaults. `src/mlpipe/cli.py` (`_spare`, `_siblings`)
- `tune` refuses search-space keys under `pipeline.`. `src/mlpipe/cli.py`
- Predict's output kind depends on the `finish` hook: `predictions` without one,
  `table` with one (its output may lose the `prediction` column). `src/mlpipe/steps/predict.py`
- Predict also logs `rows_hash` and `holdout_hash` from the bundle. `src/mlpipe/steps/predict.py`
- The NaN guard is a shared module, `check_predictions`, used by train, both evaluate
  steps and predict, kept apart so serving's closure does not include `train.py`.
  `src/mlpipe/steps/guards.py`
- A function passed to a step constructor adds its module to the code closure (`hooks`
  in `code_modules`), and `_param` rejects lambdas and closures; the plan only said
  functions become `module:qualname`. Functions nested in list or dict parameters are
  hashed by source too, and a `Path` renders as its text. `src/mlpipe/core/signature.py`
- `Step.params()` is `vars(self)` minus `name`, `key_map` and attributes starting with
  `_` (private state, e.g. a client or cache, stays out of the signature), so a step that
  sets `self.inputs` in `__init__` (`BlendStep`, `RegisterStep(recipe=)`, `PredictStep`)
  has `inputs` in its params too. Harmless, but the hash covers it twice.
  `src/mlpipe/core/interfaces.py`
- Every manifest record carries `params`, `bind` and `pipeline`, and `ManifestLog.write`
  repairs a torn last line before appending. `src/mlpipe/core/pipeline.py`, `manifest.py`
- Tracker guarding covers calls made during a run and `promote`'s (`call_tracker`; a
  tracker that fails to build warns and promotes without a registry entry).
  `src/mlpipe/core/context.py`, `src/mlpipe/cli.py`
- `plugins.py` appends the cwd to `sys.path` (it was inserted first, so a stray
  `polars.py` shadowed the library); `compose.branch` raises on a step reading a key a
  later step in the list produces; `BlendStep` ignores zero-weight sources.
  `src/mlpipe/plugins.py`, `compose.py`, `steps/blend.py`
- `check_steps` (duplicate names and keys) is split out of `Pipeline.__init__` so
  `describe` can call it. `src/mlpipe/core/pipeline.py`
- A module's `PIPELINE_CONFIG` model validates the top-level `pipeline` dict, and a
  module whose `build_steps` takes no config rejects any `pipeline` key; `demo-branches`
  defines one. `src/mlpipe/cli.py` (`_check_structure`), `steps/demo_branches.py`
- `run` prints a summary line and takes `--json`; `predict` seeds the bound
  `PredictStep`'s actual keys. `src/mlpipe/cli.py`
- `ScoreStep` adds `check_plan_fits` (a plan indexing past the table's rows raises);
  `BlendStep` also refuses differing id columns and rejects negative weights;
  `ClusterStep` adds `scale`, `n_init`, `id_columns` and refuses nulls/NaN.
  `src/mlpipe/steps/score.py`, `blend.py`, `cluster.py`
- `ExplainStep` and `EmbedStep` share `sampling.py` (`sample_rows`, `model_with`), its own
  module so an edit to one does not re-run the other. `src/mlpipe/steps/sampling.py`
- `compare` adds a `mixed` state (a run whose steps disagree on a hash is not
  comparable) and `best` only for a `comparable` verdict, excluding count-like metrics,
  NaN or missing values, ties and metrics of unknown direction. `src/mlpipe/compare.py`
- `compare --runs X` with one run compares that run's scoring steps as arms, and the
  output lists steps whose computation differs with a cause (config, params/keys,
  inputs, code) and warns when code differs; `config_diff` also covers `params`, `bind`
  and `pipeline`. `src/mlpipe/compare.py`, `src/mlpipe/cli.py`
- `runs --json` adds `legacy_records_skipped`, `mixed` and `holdout_hash`; `describe`
  takes `--config` and `--set`, shows each step's effective config and checks step
  shape; `show` takes `--config` and `--set`; `view` overlays several outputs of one
  kind, labelled by key, and takes `--color` and `--store-dir`, lists undrawable outputs under
  "Not drawn", and defaults `--out` to `reports/<pipeline>/<date>-view-<run>.html`.
  `src/mlpipe/cli.py`
- `kinds` has views for ten kinds; `graph_nodes`, `array`, `table`, `report`, `model` and
  `split` are tagged but have no view. `src/mlpipe/views.py`
- Source and table outputs are not tagged (`clean_table`, the feature tables, ingest
  files, `serve_recipe`, validation reports); only the outputs listed in the plan's
  views and the model, split and report artifacts carry kinds. `src/mlpipe/steps/features.py`,
  `ingest_file.py`, `src/mlpipe/examples/*`
- `metric_direction` is three-valued (higher, lower, unknown) over `_`/`@`-separated
  token runs; `higher_is_better` stays as the boolean form for curve summaries.
  `src/mlpipe/steps/charts.py`

## Possible problems seen while reading (not fixed here)

- None open. The two earlier ones (`show` ignoring `--set`, `describe` building no
  checks) were fixed in `4892c28`.
