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
- `rows_hash` hashes values cast to strings inside canonical JSON (so Int32 and Int64
  keys hash alike); `CVPlanStep` falls back to the era sequence, so only a group k-fold
  with neither group nor `id_column` has `None`. `src/mlpipe/steps/groupcv.py`
- The spare-step rule is not in the plan: a config-shaped module's `DEFAULT_CONFIG`
  keys are accepted as sibling subtrees, so a one-branch run does not reject the other
  branch's defaults. `src/mlpipe/cli.py` (`_spare`, `_siblings`)
- `tune` refuses search-space keys under `pipeline.`. `src/mlpipe/cli.py`
- Predict's output kind depends on the `finish` hook: `predictions` without one,
  `table` with one (its output may lose the `prediction` column). `src/mlpipe/steps/predict.py`
- Predict also logs `rows_hash` from the bundle. `src/mlpipe/steps/predict.py`
- The NaN guard is a shared module, `check_predictions`, used by train, both evaluate
  steps and predict, kept apart so serving's closure does not include `train.py`.
  `src/mlpipe/steps/guards.py`
- A function passed to a step constructor adds its module to the code closure (`hooks`
  in `code_modules`), and `_param` rejects lambdas and closures; the plan only said
  functions become `module:qualname`. `src/mlpipe/core/signature.py`
- `Step.params()` is `vars(self)`, so a step that sets `self.inputs` in `__init__`
  (`BlendStep`, `RegisterStep(recipe=)`, `PredictStep`) has `inputs` in its params too.
  Harmless, but the hash covers it twice. `src/mlpipe/core/interfaces.py`
- Tracker guarding covers calls made during a run (`call_tracker`); `promote` still
  calls `register_model` and `set_alias` on the tracker directly. `src/mlpipe/cli.py`
- `ScoreStep` adds `check_plan_fits` (a plan indexing past the table's rows raises);
  `BlendStep` also refuses differing id columns and rejects negative weights;
  `ClusterStep` adds `scale`, `n_init`, `id_columns` and refuses nulls/NaN.
  `src/mlpipe/steps/score.py`, `blend.py`, `cluster.py`
- `ExplainStep` and `EmbedStep` share `sampling.py` (`sample_rows`, `model_with`), its own
  module so an edit to one does not re-run the other. `src/mlpipe/steps/sampling.py`
- `compare` adds a `mixed` state (a run whose steps disagree on a hash is not
  comparable) and `best` only for a `comparable` verdict, excluding count-like metrics.
  `src/mlpipe/compare.py`
- `runs --json` adds `legacy_records_skipped` and `mixed`; `describe` takes `--config`
  and `--set`; `view` takes `--color` and `--store-dir`, lists undrawable outputs under
  "Not drawn", and defaults `--out` to `reports/<pipeline>/<date>-view-<run>.html`.
  `src/mlpipe/cli.py`
- `kinds` has views for ten kinds; `graph_nodes`, `array`, `table`, `report`, `model` and
  `split` are tagged but have no view. `src/mlpipe/views.py`
- Source and table outputs are not tagged (`clean_table`, the feature tables, ingest
  files, `serve_recipe`, validation reports); only the outputs listed in the plan's
  views and the model, split and report artifacts carry kinds. `src/mlpipe/steps/features.py`,
  `ingest_file.py`, `src/mlpipe/examples/*`
- `higher_is_better` matches `_`/`@`-separated token runs. `src/mlpipe/steps/charts.py`

## Possible problems seen while reading (not fixed here)

- `mlpipe show` builds the pipeline with `_load(pipeline)`, ignoring any `--set`, so for
  a config-shaped pipeline the step order used to sort the output comes from the default
  structure; steps of a non-default build sort last. `src/mlpipe/cli.py` (`show`)
- `describe` does not construct a `Pipeline`, so duplicate step names or producers show
  up only at `run`. `src/mlpipe/cli.py` (`describe`)
