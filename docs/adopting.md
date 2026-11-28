# Adopting mlpipe in an existing repo

For the agent in a host repo that already has working code. The Copier template
(ADR-0008) gives the repo its rules and a sample step; this page covers what the
template can't: wrapping code that exists. The worked precedent is the numerai repo
(its ADR-0008, "adopt mlpipe's spine"), which adopted one stage at a time from
`v0.2.0`.

## 1. Apply the template

On a branch with a clean tree: `copier copy --vcs-ref <tag> gh:nranthony/mlpipe .`
Let copier overwrite, then restore by hand from `git diff`:

- `pyproject.toml`: keep yours and add three pieces from the rendered one: `mlpipe` in
  `dependencies`, its `[tool.uv.sources]` line (the pin), and the
  `[project.entry-points."mlpipe.pipelines"]` table.
- `AGENTS.md`: keep the managed section; move your existing rules under `## Project`.
- Keep `.copier-answers.yml`; `/template-sync` needs it for every later tag.

Then `uv lock && uv sync && uv run pytest`. The sample step can stay until your first
real step replaces it.

## 2. Pick the first stage

Start at the upstream end with one stage that is deterministic and either costly or
provenance-critical: raw files → a prepared table is the usual first one. Don't start
with training loops that retrain by design (a search's trials have nothing to reuse);
their reusable by-products, such as out-of-fold predictions, come later. Prove one
stage (§5) before adding the next, and give each later stage its own `work/` item.

## 3. Write the steps

A step is a class with `name`, `inputs`, `outputs`, a `config_model` (`StrictConfig`)
and `run(ctx)`; see the rendered `pipeline.py`. Its cache key is the code closure plus
its config subtree plus its input hashes, so **everything that changes the output must
reach one of those three**, and nothing else should:

- **Raw files outside the store**: put each file's sha256 in the config, with a path
  relative to the top-level `download_dir` (outside every signature). The step
  `ctx.put`s the file and fails if the stored hash differs from the config's. Never key
  on size or mtime: a copied or touched file would recompute although its bytes are
  the same.
- **Data that is neither code nor config** (an era list, a holdout set): save it to the
  store before the run and pass it as a seed (`Pipeline.run(seeds=[artifact])`); the
  step declares it in `inputs`. A change then busts the cache.
- **Libraries whose versions decide the numbers** but whose source is outside the
  closure: put their versions in the config subtree.
- **Sibling packages the step calls**: list their prefixes in `Step.code_roots`.
  **Modules chosen at runtime** (a backend named in config): return them from
  `code_deps`.
- **Imports**: step modules import from submodules, never the package root, or every
  edit anywhere in the package invalidates the cache. Pin the closure with a test:
  `assert set(code_modules(MyStep())) == {...}` (`mlpipe.core.signature`).
- **Evaluation surfaces** (a frozen holdout, a scoring rule you must not fit to) stay
  outside steps, or enter only as seeds that the step reads for exclusion.

Polars crosses step boundaries; convert to pandas at the edges for callers that need
it.

## 4. Register and run

`build_steps()` and `DEFAULT_CONFIG` in your pipeline module, registered under the
`mlpipe.pipelines` entry point. Run through the CLI:
`uv run mlpipe run --pipeline <name>`.

Run in-process only when callers need the data back in memory and the config is
computed per call (numerai's raw-file hashes). Record that choice in an ADR. Manifests
are written exactly as by the CLI:

```python
store = LocalCasStore(state / "store")
result = Pipeline(build_steps(), store, state / "manifests" / PIPELINE_NAME,
                  config=config, project_root=REPO_ROOT).run(to_step="prep")
table = store.load(result["artifacts"]["prep_table"].content_hash)
```

Keep your own store; never share another repo's. The `gc` reachability check counts
only the manifests it can see. A tracker is optional; the manifests are the record.

## 5. Prove it

1. Run twice. The second run reports every step `cached`, with the same output hashes.
2. `uv run mlpipe lineage <hash> --pipeline <name>` walks the output back to its raw
   inputs. `uv run mlpipe show --pipeline <name>` lists the latest outputs.
3. Change one config value and check that only that step and its downstream steps
   recompute.

## 6. Record it

Write an ADR, "adopt mlpipe", before the first step lands. It records:

- the pinned tag, and the scope (which stages);
- where the store and manifests live;
- the DataFrame engine: polars between steps, plus where pandas stays and why;
- the provenance of record: whether manifests become the record, or existing sidecars
  stay and gain a pointer such as the output hash;
- the tracker: none, mlpipe's MLflow view, or an adapter over an existing tracking
  database;
- the config front end: if Hydra or similar stays, it builds the validated subtrees
  that the steps receive;
- the choices from §3 and §4: raw-file identity, seeds, CLI or in-process.

Not adopting is a legitimate outcome. Then add a STATUS entry citing the output hashes
from §5.

## 7. Reusing steps, branching, comparing (ADR-0011 to 0013)

Once one stage works, hosts can compose the generic steps instead of copying them.

- **Bind and branch.** `step.bound(name="train_b", keys={"oof_preds": "oof_preds_b"})`
  returns a copy under its own config subtree and registry keys; the step's code keeps
  its own keys. `mlpipe.compose.branch([steps], "b")` does it for a list: names get the
  `_b` suffix, and every key the list produces does too. Two steps with one name, or
  producing one key, are refused when the `Pipeline` is built.
- **Shape from config.** `build_steps(config)` (and `build_serve_steps(config)`) may take
  the config dict with `--config`/`--set` applied; a zero-argument one still works.
  Put structure parameters (how many branches, which arms) under the top-level
  `pipeline:` key and read them there. They sit outside every signature, so use them
  only for step names, key maps and constructor arguments, all of which are hashed.
  Declare `PIPELINE_CONFIG`, a `StrictConfig` model of that dict, in the module: the CLI
  validates `pipeline.*` against it, so a typo is an error instead of the default
  structure. A module whose `build_steps` takes no config rejects any `pipeline` key.
  `tune` cannot search them. Name every subtree a build may omit in `DEFAULT_CONFIG`, or
  the CLI treats it as a typo.
- **No install for experiments.** `--pipeline experiments.my_idea` runs a module in the
  working directory that defines `build_steps` (and, as usual, `DEFAULT_CONFIG`).
- **Tag outputs with kinds.** `ctx.put(obj, key, kind=kinds.PREDICTIONS)` (see
  `mlpipe.kinds` for each kind's columns) lets `mlpipe view` draw the output and
  `ScoreStep` / `BlendStep` read it. A step that emits `predictions` puts id columns
  first, then `prediction`, then the target. Arrays may cross steps as `.npy`
  (`ext="npy"`, kind `array`).
- **Optional backend capabilities.** `contributions(X)` (rows x features + 1 bias) enables
  `ExplainStep`; `embed(X)` (rows x width) enables `EmbedStep`. Both take and return our
  types only (polars in, numpy out).
- **Give the split an `id_column`.** `cvplan.id_column: <row key>` (either split step;
  a list of columns when no single one is unique, e.g. `[ticker, date]`)
  makes the split record a `split_rows_hash` of the actual rows. Without it a group
  k-fold records `None` (`CVPlanStep` falls back to the era column). The scoring steps
  (`ScoreStep`, both evaluate steps) compute `rows_hash` over the split's hash and every
  non-`prediction` column of the table they score (keys and target), and the evaluate
  steps add `holdout_hash`; `mlpipe compare` needs `plan_hash`, `rows_hash` and
  `holdout_hash` to match. A host's own scoring step does not get this for free: use
  `mlpipe.steps.identity.scored_rows_hash` and `holdout_hash` and put both in its step
  meta (`ctx.log_meta`), or `compare` reads its runs as unverified.
- **Keep non-behaviour state private.** A step's constructor attributes are hashed
  (`Step.params()`), so one that is not behaviour (a client, a cache, a handle) goes in a
  `_private` attribute, which is left out; a `Path` is hashed as its text, and a function
  nested in a list or dict parameter has its module's source hashed. Anything else
  that cannot be rendered raises.
- **Read and compare.** `mlpipe describe`, `runs`, `compare` and `view` need no script;
  see the `experiment` and `report` skills.

**What changes for an existing host on upgrade:**

- A step with constructor state (`IngestFileStep`, `RegisterStep(recipe=…)`,
  `PredictStep(…)`, your own) now has it in its signature, and every step whose source
  mlpipe edited moves too. Expect one recompute; identical bytes come out.
  `numerai-example` retrains once. A constructor argument the signature cannot render
  (a lambda, a closure, an object) now raises: pass scalars, lists, dicts or
  module-level functions.
- `--set tracker.*` and `--set tune.*` now take effect (overrides are applied before the
  tracker and tune settings are read).
- Duplicate step names, or two steps producing one key, are refused at construction.
- Early-stopping parameters on the LightGBM backends are rejected, and a backend that
  returns NaN for a scored row fails the step. A model stored before `backend_module`
  existed still serves.
- Manifests gain `kinds`, `params`, `bind` and `pipeline`; older records lack them
  (`kinds` reads as untagged).
- Split steps log `split_rows_hash`, not `rows_hash`; `rows_hash` now comes from the
  scoring steps, and a plan pickled earlier is still read.
- A zero-argument `build_steps()` needs no change.

## When mlpipe is wrong

Never patch it in the host. Write the problem as an "mlpipe follow-up" bullet in the
work item where you met it, with a minimal repro. The human carries it to mlpipe. A fix
ships as a tag, and the host takes it with `/template-sync`.
