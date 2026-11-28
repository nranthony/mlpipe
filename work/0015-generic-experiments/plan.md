# Plan: generic, agent-operated experiments

investigated-at: `main 18eb27b` — 2026-11-19. Branch: `work/0015-generic-experiments`.

Opened straight as a plan (pre-decided work, `work/README.md` lifecycle 1): the owner
asked for plan → branch → implement in one go on 2026-11-19, so this plan has no
approval stop. The gate is the branch: nothing here is merged, tagged or released.
The three ADRs it drafts stay **Proposed** until the owner reviews the branch.

## Problem and intended outcome

A five-reviewer audit (2026-11-19, this session) found the engine sound for one
supervised tabular model per pipeline, with three classes of gap:

1. **Correctness bugs** that can produce a wrong result with no error.
2. **Rigidity**: generic steps have one fixed name and fixed artifact keys, so a
   pipeline cannot hold two branches; pipeline shape cannot depend on config; results
   other than "one prediction table" have no shape and no view; comparing runs needs a
   hand-written script.
3. **Agent friction**: a new pipeline needs an installed entry point; there is no way
   to list runs, pick one, describe a pipeline or dump its default config.

Intended outcome: the owner states a hypothesis in conversation; an agent writes a
small pipeline module in the host repo from generic parts (branches, clustering,
blends, custom steps), runs it through the CLI, and both then look at kind-driven
views and run comparisons. Requests used to test the design: clustering as a feature
with explainability; parallel branches into an ensemble; shrec driver clustering;
UMAP graph + message-passing vs spectral models; wavelet bands into per-band minGRU
with latent inspection.

## Verified evidence and constraints

All **Confirmed** by reading the code at `18eb27b` unless marked.

- A step's constructor arguments are in no signature (`core/signature.py:154-162`):
  the payload is name, code closure, config subtree, input hashes.
- Steps are wired by artifact key through one registry (`core/context.py:52`); the
  step list is ordered but any step can read any earlier key. Branching is blocked
  only by fixed `name`/`inputs`/`outputs` class attributes (`steps/train.py:69-71`
  and peers) and by config being keyed on step name.
- `build_steps()` takes no arguments (`cli.py:67`); `--set` is applied inside
  `Pipeline.run`, after the tracker and tune settings were read (`cli.py:47-51`).
- Pipelines resolve only through builtins and installed entry points (`plugins.py`).
- The store has four codecs: parquet, joblib, json, html (`core/store.py:33-45`).
- `plan_hash` covers eras + cv config (`steps/cvplan.py:53`) or unique groups / row
  count + cv config (`steps/groupcv.py:45`). Two tests pin the era formula as
  row-count-invariant on purpose (`tests/test_cycle5_cvplan.py:52`,
  `tests/test_work0006_phase2.py:56`).
- `ManifestLog.entries()` re-parses the whole index per lookup and raises on a torn
  line (`core/manifest.py:74-84`).
- Hard rules that bind this work (AGENTS.md): steps touch the world only through
  `RunContext`; `core/` imports only stdlib + base deps (ADR-0004,
  `tests/test_core_boundary.py`); no model-library imports outside backends; config
  through `StrictConfig`; new dependencies need an ADR. **This plan adds no
  dependency.**
- `uv run` needs `--no-sync` in the sandbox (it otherwise tries to build hatchling
  from a closed registry).
- **Overlap:** `work/0014` (Draft) proposes configurable feature selection and moving
  `cvplan` to the example, and waits on the owner's A/B/C answer. This plan does not
  touch feature selection or `cvplan`'s location, and keeps the pinned era
  `plan_hash` formula so 0014 stays decidable on its own.

## Scope and explicit non-goals

In scope: the contracts C1–C14 below, the audit bug fixes listed under each, tests,
docs, one new repo skill (`experiment`).

Non-goals:
- No new dependency; no shrec / UMAP / wavelet / graph / minGRU code. Those are host
  repo work that this plan makes expressible.
- Serving an ensemble or a clustered model (`register`/`predict` stay one model, one
  transformer). A bundle built on a branch that adds features serving cannot rebuild
  fails loudly at predict; that is accepted for now.
- Proper early stopping (an inner split inside each fold). It is rejected loudly
  instead (C12).
- `tune` over pipeline structure; categorical search spaces.
- work/0014's items; a version bump or tag; LightGBM `Dataset` reuse across folds.
- `path_of` with one hash under two extensions (audit low #12) — left as is.

## Assumptions and open questions

- **Inferred**: LightGBM's sklearn wrapper supports `predict(X, pred_contrib=True)`.
  Validate by running it in C13's test; if absent, `ExplainStep` ships without the
  LightGBM capability and says so.
- **Needs-decision (owner, at review, not blocking)**: accept ADR-0011/0012/0013;
  whether this ships as `v0.4.0` together with work/0014.
- **Needs-decision (owner)**: where host experiments live. The loader (C7) makes any
  module importable from the working directory usable; a dedicated research host repo
  is the recommendation (ADR-0005 keeps domain code out of this library).

## Proposed design: contracts

### C1 — step parameters and binding (`core/interfaces.py`, `core/signature.py`) — ADR-0011
- `Step.key_map: dict[str, str] = {}` (class default; never mutated in place):
  logical key → actual registry key.
- `Step.bound(name: str | None = None, keys: dict[str, str] | None = None) -> Step`:
  shallow copy with the name and/or key map replaced (maps merge). A key not in the
  step's `inputs` ∪ `outputs` raises `KeyError`.
- `Step.actual(key) -> str`: `key_map.get(key, key)`.
- `Step.params() -> dict`: the instance's own attributes (`vars(self)`) except `name`
  and `key_map`, `None` values dropped. A function becomes `"module:qualname"`;
  scalars, lists, tuples and dicts pass through; anything else raises `TypeError`
  when the signature is computed (fail loud, never silently unhashed).
- Signature payload gains `"params"` and `"bind"`, **each only when non-empty**, so a
  step with no instance state keeps its signature. Payload `inputs` stay keyed by
  logical key.
- `canonical_json`: sets and frozensets serialise as sorted lists (audit core #4).

### C2 — RunContext key translation (`core/context.py`, `core/pipeline.py`)
- `reset_step(declared, key_map=None)`. `get`, `get_lazy`, `put`, `put_alias` and
  `input_hashes` take **logical** keys; the registry, manifests (`inputs`, `outputs`)
  and `Pipeline.run`'s returned `artifacts` use **actual** keys. `input_hashes`
  returns a dict keyed by the logical keys it was asked for.
- `Pipeline.__init__` raises `ValueError` on two steps with one name, or two steps
  producing one actual key.

### C3 — branches (`src/mlpipe/compose.py`, new, outside core)
- `branch(steps, label, shared=()) -> list[Step]`: each step renamed
  `f"{name}_{label}"`; every output key produced inside the list and not in `shared`
  becomes `f"{key}_{label}"`, and inputs referring to those keys follow. Keys produced
  outside the list are untouched.

### C4 — artifact kinds (`core/interfaces.py`, `core/context.py`, `core/pipeline.py`, `src/mlpipe/kinds.py`) — ADR-0012
- `ctx.put(obj, key, *, ext="parquet", kind=None)`; `put_alias` carries the source's
  kind. The kind lives in `Artifact.meta["kind"]`.
- A manifest gains `"kinds": {actual_key: kind}` for outputs that have one; a cache
  hit copies it from the cached record.
- `mlpipe/kinds.py` (stdlib only): the vocabulary as constants with a one-line shape
  each — `table`, `predictions`, `curves`, `importance`, `attribution`, `embedding`,
  `assignments`, `graph_nodes`, `graph_edges`, `series`, `matrix`, `array`, `metrics`,
  `report`, `model`, `split`. Advisory: an unknown kind is allowed.

### C5 — array artifacts (`core/store.py`) — ADR-0012
- Codec `npy`: `np.save(allow_pickle=False)` / `np.load(allow_pickle=False)`. No
  `npz` (zip timestamps make the bytes, and so the hash, non-deterministic).

### C6 — config-shaped pipelines (`core/config.py`, `cli.py`) — ADR-0011
- `PipelineConfig.pipeline: dict[str, Any] = {}`: structure parameters.
- `build_steps` / `build_serve_steps` may take one positional argument: the raw config
  dict with `--config` and `--set` already applied. Zero-argument functions keep
  working.
- The CLI applies overrides **before** building steps, the tracker and tune settings
  (fixes audit core #7). `tune` rejects a search-space key under `pipeline.`.
- Structure parameters are outside signatures, so they may reach a step only as its
  name, keys or constructor arguments (all hashed by C1).

### C7 — project-local pipelines (`plugins.py`) — ADR-0011
- `--pipeline` resolves a registered name first. Otherwise, with the working
  directory on `sys.path`, a dotted module path that imports and defines
  `build_steps` is used (e.g. `experiments.cluster_ablation`). The manifest log
  directory is the name as given. The error for an unknown name lists the registered
  names and states the module-path form.

### C8 — manifest log (`core/manifest.py`)
- `entries()` reads incrementally (remembers its byte offset, parses only complete
  new lines, resets if the file shrank) and skips an unparsable line with one
  `warnings.warn` instead of raising (audit core #3, efficiency #4).

### C9 — run robustness (`core/pipeline.py`, `cli.py`, `gc.py`, `baselines.py`)
- Tracker calls are guarded: a tracker exception is warned about and never aborts a
  run or suppresses a manifest. `BaseException` (Ctrl-C) writes the failed manifest
  before re-raising.
- Unknown `--from`/`--to` and `--from` after `--to` raise `ValueError` naming the
  steps; the CLI turns it into a usage error. `--set key` without `=`, or through a
  non-dict node, raises `ValueError`.
- `gc`: a timestamp with no timezone is read as UTC. `baselines.yaml` is written via
  temp file + rename.

### C10 — split identity (`steps/groupcv.py`, `steps/cvplan.py`, eval steps, `steps/register.py`) — ADR-0013
- `plan_hash` formulas are unchanged (two tests pin the era one).
- `FoldPlan.meta["rows_hash"]`: sha256 over the row-order sequence that identifies
  which rows are in which fold — the group column's values (groupcv with a group
  column), the era column's values (cvplan), or a new optional `id_column`'s values
  (`GroupKFoldConfig.id_column`, `CVConfig.id_column`; takes precedence). With none
  of these it is `None`.
- `eval_report` and the model bundle carry `rows_hash` beside `plan_hash`; both steps
  log it as meta. Titanic's default config sets `cvplan.id_column: PassengerId`.
- Comparison rule (C14): two runs are comparable only if `plan_hash` **and**
  `rows_hash` match; a `None` `rows_hash` is reported as "row identity unverified".
- `CVConfig.n_folds` gets `ge=2`; a fold with an empty train or validation side
  raises at plan time (audit ML #6).

### C11 — train and predict guards (`steps/train.py`, `steps/predict.py`, `steps/tabular_eval.py`, `examples/numerai/evaluate.py`)
- Train raises if a backend returns NaN for a row it was asked to predict; evaluate
  raises on NaN holdout predictions; predict raises on NaN predictions. Metrics then
  drop only rows no fold validated (audit ML #4).
- The model artifact also stores `backend_module`; predict hashes that module, not
  `type(model).__module__` (audit core #2). An artifact without the field falls back
  to the old behaviour.

### C12 — backends (`backends/lightgbm_backend.py`, `backends/torch_backend.py`, `steps/charts.py`)
- LightGBM: early-stopping parameters are rejected with a clear error (the eval set
  is the fold's own validation rows; audit ML #2). `astype(np.float32, copy=False)`.
  New optional capability `contributions(X) -> np.ndarray` (rows × features + 1).
- Torch: nulls or NaN in `X` raise at `fit`/`predict` (audit ML #5). New optional
  capability `embed(X) -> np.ndarray` (last hidden layer).
- `higher_is_better` matches whole metric names or `_`/`@`-separated tokens, so
  `mape` is minimised (audit ML #8).

### C13 — generic steps for the tested requests (new files under `steps/`)
- `ScoreStep` (`steps/score.py`): any `predictions` table + `fold_plan` →
  `score_report` (kind `metrics`: metrics by task, `plan_hash`, `rows_hash`). No
  model needed, so it scores blends and any host model's output.
- `BlendStep` (`steps/blend.py`): `BlendStep(sources=[...])`, config `weights`
  (default equal) → `blend_preds` (kind `predictions`). Refuses sources whose row
  count or target column differ.
- `ClusterStep` (`steps/cluster.py`): k-means fitted on the train table only (sklearn,
  already in the `ml` extra) → `clustered_table`, `clustered_validation` (feature
  tables plus `feature_cluster`), `cluster_assignments` (kind `assignments`),
  `fitted_clusterer`. Config: `k`, `seed`.
- `ExplainStep` (`steps/explain.py`): `model` + `feature_validation` →
  `attributions` (kind `attribution`: per feature mean and mean-absolute
  contribution). Needs the backend's `contributions`; otherwise a clear error.
- `EmbedStep` (`steps/embed.py`): `model` + `feature_validation` → `embeddings` (kind
  `embedding`: id columns + `e0…`). Needs the backend's `embed`.
- Existing steps tag their outputs with kinds.
- Builtin pipeline `demo-branches` (`steps/demo_branches.py`): demo-tabular data, a
  plain branch and a clustered branch built with `branch()`, a blend, a score per
  branch and for the blend, an explain step. Structure parameter
  `pipeline.branches`. It is the acceptance vehicle.

### C14 — agent surface (`cli.py`, `src/mlpipe/views.py`, `src/mlpipe/compare.py`, `.claude/skills/`)
- `mlpipe describe --pipeline P [--json]`: steps in order with actual inputs/outputs,
  each step's config schema, and the default config.
- `mlpipe runs --pipeline P [--limit N] [--json]`: one row per `run_id`: time, tag,
  step statuses, metrics, `plan_hash`, `rows_hash`.
- `mlpipe show --run <run_id prefix | tag>`: that run instead of the latest.
- `mlpipe compare --pipeline P --runs a,b[,…] [--out page.html] [--json]`: metrics
  side by side, only the config keys that differ, and a validity verdict from C10.
  When the verdict is not "comparable" it says so and names no winner.
- `mlpipe view --pipeline P [--runs …] [--key K] --out page.html`: renders every
  kind-tagged output of the chosen runs with the view registered for its kind
  (`views.py`: `predictions`, `curves`, `importance`, `attribution`, `embedding`
  (2-D PCA by numpy SVD, colour by any column), `assignments`, `graph_edges`,
  `series`, `matrix`, `metrics`), overlaying runs where the kind allows. Read-only;
  pages list the hashes they read (ADR-0010). Large frames are sampled, never
  embedded whole.
- Skill `experiment`: hypothesis → pipeline module → run → compare/view → report.
  The `report` skill gains the multi-run route.

## Alternatives considered

- **Parameterise every step's keys by hand** (as `IngestFileStep` does): touches every
  step and every future host step. Binding in the context (C1/C2) makes all steps
  reusable with no edits.
- **A universal model port** for graphs and sequences: rejected. The generic unit is
  the step; standard output kinds (C4) are what downstream steps and views share.
- **Changing the `plan_hash` formulas**: rejected for now. It breaks two pinned tests
  and makes the recorded Numerai baseline incomparable by hash although its rows are
  identical. `rows_hash` beside it closes the hole at the comparison.
- **`--pipeline path/to/file.py`**: a file loaded by path has no importable module
  name, so the signature's `find_spec` closure cannot hash it. A module path can.
- **Adopting an orchestrator (ZenML/Kedro)**: DESIGN.md §0 decision; not reopened.

## Ordered implementation steps

Wave 1 (parallel, disjoint files):
1. **Core** — C1, C2, C4 (core part), C5, C6, C7, C8, C9. Files: `core/*`, `cli.py`
   (loader only), `plugins.py`, `gc.py`, `baselines.py`, new `compose.py` (C3),
   `kinds.py`. Tests: `tests/test_work0015_core.py`.
2. **Modelling fixes** — C10, C11, C12. Files: `steps/*` (existing), `backends/*`,
   `examples/*`. Tests: `tests/test_work0015_ml.py`; `tests/test_cycle5_cvplan.py`
   gains the `n_folds` bound only.

Wave 2 (parallel, after wave 1 is green and committed):
3. **Generic steps** — C13. New files under `steps/`, kind tags in existing steps,
   `plugins.py` builtin entry. Tests: `tests/test_work0015_steps.py`.
4. **Agent surface** — C14. `cli.py`, `views.py`, `compare.py`. Tests:
   `tests/test_work0015_surface.py`.

Wave 3:
5. Independent review of the whole diff; fixes.
6. Hands-on trial from a scratch directory (titanic + demo-branches: run, cache hit,
   compare, view).
7. Docs: DESIGN.md §0–§5, AGENTS.md, `docs/adopting.md`, the two skills,
   `goals/STATUS.md` entry.

## Compatibility and migration effects

- A step with no instance state and unchanged source keeps its signature (C1). Every
  step file this plan edits moves its signature once: all pipelines re-run their
  train-side steps. Titanic takes seconds; `numerai-example` retrains once (~30 min),
  which STATUS already records as owed.
- `IngestFileStep`, `RegisterStep(recipe=…)` and `PredictStep(…)` have instance state,
  so their signatures move; they re-run and re-emit identical bytes.
- Manifests gain `kinds`; older records lack it and readers treat it as absent.
- Model artifacts gain `backend_module`; older ones still serve.
- Zero-argument `build_steps()` hosts (numerai, the Copier template) are unaffected.
- `--set tracker.*` / `--set tune.*` now take effect — a behaviour change.

## Security, reliability, rollback

- C7 imports a module from the working directory: the same trust as running a script
  there. No network, no new dependency.
- Rollback is dropping the branch; run data written by new code is additive
  (manifests with extra fields) and readable by `v0.3.0`.

## Validation plan

Commands from AGENTS.md / the `report` skill, with the sandbox's `--no-sync`:

    uv run --no-sync pytest tests/ -q
    uv run --no-sync ruff check src tests
    uv run --no-sync pytest tests/ -q -k work0015
    uv run --no-sync mlpipe run --pipeline demo-branches   # twice: second run all cached

## Acceptance criteria

- Full suite and ruff pass; `tests/test_core_boundary.py` unchanged and passing.
- A test reproduces each fixed audit bug and now passes (constructor-arg cache hit,
  re-exported backend at predict, torn index line, tracker failure, Ctrl-C manifest,
  `--set tracker.*`, NaN predictions, torch nulls, `mape`, early stopping).
- `demo-branches` runs via the CLI, a second run is all `cached`, changing one
  branch's hyperparameter re-runs only that branch and the blend.
- `mlpipe compare` on two titanic runs with different `clean.seed` reports them not
  comparable; with different `train` params, comparable.
- `mlpipe view` renders a page for `demo-branches` containing predictions,
  attribution and assignments views.

## Risks and sequencing

- C2 is the riskiest edit (every artifact read and write passes through it): wave 1
  must be fully green before wave 2 starts.
- Two agents share one working tree in each wave; they own disjoint files and only
  the orchestrator runs the full suite and commits.
- Core size: the orchestration modules were 757 lines before this work and will grow
  (ADR-0004's soft signal): justified in the STATUS entry.

## Task breakdown

- [ ] W1-core · [ ] W1-ml · [ ] commit
- [ ] W2-steps · [ ] W2-surface · [ ] commit
- [ ] W3-review · [ ] W3-trial · [ ] W3-docs · [ ] commit
