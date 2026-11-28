---
name: experiment
description: Turn a data hypothesis discussed with the user into a runnable mlpipe experiment — a pipeline module built from generic steps, branches and (where needed) a custom step — then run it, compare runs honestly and show the results. Use when asked to try, test or compare an algorithm, feature set, clustering, ensemble, transform or any "what if we…" on a dataset.
---

# Experiment (ADR-0011, ADR-0012, ADR-0013)

An experiment is a pipeline module plus the runs it produced. The conversation
decides the hypothesis; this procedure makes it reproducible. Every run goes through
the CLI (AGENTS.md): never import pipeline internals to execute a step.

**Invocation.** Inside the mlpipe checkout: `uv run --no-sync mlpipe …`. From a host
project that has mlpipe installed, the same from that project's root. From any other
directory, name the environment: `uv run --no-sync --project <repo with mlpipe> mlpipe …`,
and run report scripts with that environment's Python. Run data (`store/`,
`manifests/`, `reports/`) lands in the directory you run from, so always run from the
project root.

## 1. Pin the hypothesis before writing anything

State back to the user, in one or two sentences each:

- **Claim** — what should improve or become visible, and on which metric.
- **Control** — the arm or run it is compared against. It must be scored on the same
  rows with the same split, or the comparison is void (step 5).
- **What would count as "no"** — decide the noise floor first. A difference smaller
  than the spread across folds, or a handful of rows on a small holdout, is not a
  result. Out-of-fold and holdout metrics can disagree; say which one the claim is
  about. Where a model has a seed (`<train step>.model.params.seed`; a data
  generator's `make.seed` changes the data, which is a different question), the
  cheapest floor is the control re-run at two or three seeds: a difference inside
  that spread is "not shown". Each branch's train step has its own seed key.

If the claim needs data the pipeline does not ingest, a package that is not
installed, or a GPU job that could pass 12 GB, stop and say so: installs and new
dependencies are human steps with an ADR (AGENTS.md).

## 2. See what already exists

```bash
mlpipe describe --pipeline <name>     # steps, their actual keys, config schema, defaults
mlpipe runs --pipeline <name>         # earlier runs (errors if there are none yet)
```

Prefer, in this order:

1. **A config change** on an existing pipeline (`--set step.key=value --tag <slug>`):
   a model kind, hyperparameters, a transformer, a cluster count.
2. **A structure parameter** the pipeline already reads (`--set 'pipeline.x=…'`).
3. **A new pipeline module** (step 3) when the shape of the flow changes.

## 3. Write the pipeline module

Experiments live in the host repo as importable modules: `experiments/__init__.py`
plus `experiments/<slug>.py`, run as `--pipeline experiments.<slug>` from the repo
root (no install). `src/mlpipe/steps/demo_branches.py` is the worked example; read it
before writing the first one.

```python
"""<the claim, the control, the metric>"""
from mlpipe.compose import branch
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe import kinds
from mlpipe.steps.demo_tabular import MakeCustomers        # or your ingest/clean steps
from mlpipe.steps.features import FeatureStep
from mlpipe.steps.groupcv import GroupKFoldStep
from mlpipe.steps.score import ScoreStep
from mlpipe.steps.train import TrainStep


class InteractConfig(StrictConfig):
    left: str = "feature_x1"
    right: str = "feature_x2"


class InteractStep(Step):
    """Adds left*right as a feature. Stateless: nothing is fitted."""
    name = "interact"
    inputs = ["feature_table", "feature_validation"]
    outputs = ["interacted_table", "interacted_validation"]
    config_model = InteractConfig

    def run(self, ctx):
        cfg = InteractConfig.model_validate(ctx.config.get(self.name, {}))
        outs = {}
        for src, dst in zip(self.inputs, self.outputs):
            df = ctx.get(src)
            df = df.with_columns((df[cfg.left] * df[cfg.right]).alias("feature_interaction"))
            outs[dst] = ctx.put(df, dst, kind=kinds.TABLE)
        return StepResult(outputs=outs)


class Structure(StrictConfig):       # validates the top-level `pipeline:` key
    arms: list[str] = ["base", "interact"]

PIPELINE_CONFIG = Structure


def _score() -> Step:                # ScoreStep reads `predictions`: here, train's OOF table
    return ScoreStep().bound(keys={"predictions": "oof_preds"})


def _arm(label: str) -> list[Step]:
    if label == "base":
        return branch([TrainStep(), _score()], label)
    # a step that must read another table than its default is rebound BEFORE branch()
    return branch([InteractStep(),
                   TrainStep().bound(keys={"feature_table": "interacted_table"}),
                   _score()], label)


def build_steps(config):
    arms = Structure.model_validate(config.get("pipeline") or {}).arms
    return [MakeCustomers(), FeatureStep(), GroupKFoldStep(),      # one split, shared
            *[s for label in arms for s in _arm(label)]]


_TRAIN = {"model": {"kind": "lightgbm", "params": {"n_estimators": 60, "n_jobs": 1}},
          "target": "spend"}
DEFAULT_CONFIG = {
    "pipeline": {"arms": ["base", "interact"]},
    "cvplan": {"n_folds": 4, "group_column": "customer_id"},
    # one subtree per step NAME; branch() renames a step to <name>_<label>
    "train_base": dict(_TRAIN), "score_base": {"task": "regression"},
    "interact_interact": {}, "train_interact": dict(_TRAIN),
    "score_interact": {"task": "regression"},
}
```

What `branch(steps, label)` does: renames each step `<name>_<label>` (so its config
subtree is `<name>_<label>`), and renames every key produced inside the list to
`<key>_<label>`, following the list's own reads of it. Keys produced upstream of the
branch (the feature table, the fold plan) stay shared. Check the result with
`describe` rather than guessing a key.

Rules that keep the cache and the comparison honest:

- **One split, shared.** Build the fold plan once, upstream of every branch. Give the
  split step an `id_column` when the table has a unique row id (a list when the key
  is composite: `["ticker", "date"]`); a group column works too.
- **Constructor arguments are for structure** (which keys, which hook); **config is
  for values you will vary** (`--set`). Both are in the signature, and so is the
  source of the step's module and of any function you pass in: editing your step's
  code re-runs exactly that step and what depends on it.
- **A custom step** touches the world only through `ctx`, declares every input, has a
  `StrictConfig` model, and tags outputs with a kind from `mlpipe.kinds` (emit the
  columns that kind's comment names) so `view` can render them. Anything that learns
  from data fits on the training rows only; if it is transductive (sees all rows) say
  so in its docstring so the reader knows what the score means.
- **Model libraries stay in a backend**, never in a step.
- A step that predicts with a branch's model must read that branch's feature tables
  (rebind `feature_validation` too), or predict fails on mismatched columns.

### Beyond tabular: series, graphs, latent spaces, unsupervised arms (work/0016)

The same verbs apply; only the steps differ. Read the named demo before writing a
module of that family, and `describe` it for the exact keys.

| The request mentions | Steps | Worked example |
|---|---|---|
| time series, frequency bands, wavelets, a recurrent model | `steps/series.py`: `WaveletStep(levels=L)` → `band_d1…dL`, `band_aL`; `WindowStep` turns a series table into one window per row; `train.model.kind: mingru` | `demo-series` |
| "where in time does the model react", latent space | `steps/latent.py`: `LatentStep` → `latent`, `latent_timeline`, `saliency_timeline`, `saliency_lags`, `key_moments` | `demo-series` |
| a graph from features (UMAP-style), node models, spectral methods | `steps/graph.py`: `GraphStep`, `SpectralEmbedStep`; `steps/graph_train.py`: `GraphTrainStep` with `graph_sage` / `graph_cheb`, `model.params.node_features` | `demo-graph` |
| "which series/columns belong together" | `steps/associate.py`: `AssociateStep` (from series, or `precomputed=True` from a similarity matrix) | `experiments/shrec_drivers.py` |
| a library mlpipe does not ship (shrec, …) | a host step that imports it lazily and sets `code_roots = ("<lib>.",)` | `experiments/shrec_drivers.py` |

Things that decide whether the result means anything:

- **A sequence is a window row.** `WindowStep` writes lag columns
  `feature_<channel>__t-<k>`; the minGRU backend reads the layout from those names, so
  TrainStep, ScoreStep, BlendStep and `compare` work unchanged. Windows never cross a
  block, and `block` is the group column for the fold plan.
- **Many series in one table (a panel: one row per entity and time)**: set
  `entity_column` on `wavelet`, every `window_*` and `latent_*`. Windows and filters
  then stay inside an entity and skip, never bridge, an absent date; read the step's
  meta (`mlpipe show --run <tag> --json`) for how many windows gaps removed. Give
  the split the composite key: `id_column: ["<entity>", "<time>"]`. State the spacing
  (`step: 7` for weekly dates counted in days) when entities differ in density; every
  entity must sit on that one grid. If the target is itself a forward label over H
  steps, add H to `warmup`.
- **The wavelet bank is causal** (trailing filters): safe for a forecasting target.
  Only Haar is built in; another wavelet needs the `wavelet` extra (ADR-0014). A
  longer filter looks back further: (filter length - 1) x (2^levels - 1) rows (db4,
  3 levels: 49). Set every arm's `window_*.warmup` to at least that plus
  `seq_len - 1`, or the band arms lose rows the raw arm keeps (blend refuses, and
  `compare` says "not comparable") and a block's first windows reach into the
  previous block. A longer filter also lags the signal more, which costs a
  short-horizon forecast.
- **Bands at their own resolution are not comparable.** With `wavelet.decimate=true`
  each band keeps its own rows, so `compare` says "not comparable": report each band's
  numbers separately. To rank or blend bands, keep `decimate=false` and align the
  windows (`window.origin`, `window.warmup`), as `demo-series` does.
- **Graph steps are transductive**: the graph and the spectral embedding see every
  row's features (never the target); `GraphTrainStep` keeps non-train labels out of
  the loss. Say "transductive" when reporting, and note the model cannot be served by
  `predict`.
- **Unsupervised arms have no split**, so `compare --runs <tag>` shows their metrics
  side by side with the verdict "not comparable" and names no best. That is the
  correct reading: say which is larger, and that nothing vouches for the rows.
- **Key moments are candidates, not findings.** `key_moments` ranks times by latent
  speed and by saliency on the rows `LatentStep` was given (default: the validation
  windows). Check them against the series before telling the user an event matters.
- **A config default you want gone** is cleared with `--set <step>.<key>=null`
  (`associate.k=null` to cut by `threshold` instead).
- **Missing package** (`umap-learn`, PyWavelets, shrec's dependencies): stop and give
  the install command from ADR-0014; do not work around it.

Check the shape before running anything heavy:

```bash
mlpipe describe --pipeline experiments.<slug>
```

## 4. Run

```bash
mlpipe run --pipeline experiments.<slug> --tag <slug>-smoke --set <small sizes>   # plumbing only
mlpipe run --pipeline experiments.<slug> --tag <slug>
mlpipe run --pipeline experiments.<slug> --tag <slug>-again  # must be all `cached`
```

`run` ends with a line naming the run id and tag; use the tag (or the id's first
characters) to select the run afterwards. A tag shared by several runs selects the
newest and prints a note each time, so give the cached re-run its own tag. A smoke run proves plumbing and is never
compared with a full run. If the second full run is not all `cached`, something is
non-deterministic: fix that before reading any metric. Variants are further runs with
`--set … --tag <slug>-<variant>`. **Give a run made after a code edit its own tag**
and say what changed: config alone will not show it.

## 5. Compare

```bash
mlpipe compare --pipeline experiments.<slug> --runs <tag>            # arms inside one run
mlpipe compare --pipeline experiments.<slug> --runs <tag>,<tag>      # run against run
```

Read the verdict line first. Only `comparable` (same `plan_hash`, same `rows_hash`,
and the same `holdout_hash` where there is one) supports "A beat B". On any other
verdict, report the numbers as separate facts and say why they cannot be ranked —
never name a winner. Then read the config diff (config values, `pipeline.*` structure,
constructor params and keys) and the "computation differs" list, which gives each
step's cause: `config`, `params/keys`, `inputs` (something upstream changed) or `code`. A star marks the better value of one
metric; it is not a judgement that the difference is larger than noise, and metrics
can disagree with each other.

## 6. Look

```bash
mlpipe view --pipeline experiments.<slug> --runs <a>,<b> --out reports/<slug>/<date>-<what>.html
```

`view` renders every kind-tagged output with the view for its kind and overlays runs
and branches. To read an output as numbers (cluster assignments, an association
matrix, key moments, a metrics report) use
`mlpipe peek --pipeline <p> --run <tag> --key <output key> [--rows N] [--json]`;
you cannot see the page's figures, so quote numbers from `peek` or `compare`. For a question the standard views do not answer (a latent space linked
to a timeline, a bespoke diagnostic), write a report script with the `report` skill;
it reads the same stored artifacts (`mlpipe show --run <tag> --json` gives the paths).

## 7. Tell the user

Lead with the answer to the claim from step 1 — supported, not supported, or not
shown either way — then the evidence: the metric for each arm, the size of the
difference against the noise floor you set, the verdict line, the hashes, the page
path. Say what was not tested (other seeds, other fold counts). Nothing is promoted
by an experiment; `mlpipe promote` is a separate, explicit act (ADR-0006).
