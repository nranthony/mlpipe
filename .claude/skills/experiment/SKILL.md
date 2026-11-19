---
name: experiment
description: Turn a data hypothesis discussed with the user into a runnable mlpipe experiment — a pipeline module built from generic steps, branches and (where needed) a custom step — then run it, compare runs honestly and show the results. Use when asked to try, test or compare an algorithm, feature set, clustering, ensemble, transform or any "what if we…" on a dataset.
---

# Experiment (ADR-0011, ADR-0012, ADR-0013)

An experiment is a pipeline module plus the runs it produced. The conversation
decides the hypothesis; this procedure makes it reproducible. Every run goes through
the CLI (AGENTS.md): never import pipeline internals to execute a step.

In this sandbox every command is `uv run --no-sync mlpipe …`.

## 1. Pin the hypothesis before writing anything

State back to the user, in one or two sentences each:

- **Claim** — what should improve or become visible, and on which metric.
- **Control** — the run it is compared against. It must share the same rows and the
  same split, or the comparison is void (step 5).
- **What would count as "no"** — a difference that small folds or a tiny holdout
  cannot support is not a result. Say what size of difference you will treat as noise.

If the claim needs data the pipeline does not ingest, a package that is not
installed, or a GPU job that could pass 12 GB, stop and say so: installs and new
dependencies are human steps with an ADR (AGENTS.md).

## 2. See what already exists

```bash
mlpipe describe --pipeline <name>          # steps, their keys, config schema, defaults
mlpipe runs --pipeline <name>              # earlier runs: tags, metrics, hashes
```

Prefer, in this order:

1. **A config change** on an existing pipeline (`--set step.key=value --tag <slug>`):
   a different model kind, hyperparameters, a transformer, a cluster count.
2. **A structure parameter** the pipeline already reads (`--set 'pipeline.x=…'`).
3. **A new pipeline module** (step 3) when the shape of the flow changes.

## 3. Write the pipeline module

Experiments live in the host repo as importable modules, e.g.
`experiments/<slug>.py`, run as `--pipeline experiments.<slug>` from the repo root
(no install needed). The module defines `DEFAULT_CONFIG` and `build_steps(config)`.

```python
from mlpipe.compose import branch
from mlpipe.steps.blend import BlendStep
from mlpipe.steps.score import ScoreStep
from mlpipe.steps.train import TrainStep

def build_steps(config):
    upstream = [...]                       # ingest, clean, features, split
    arms = [branch([TrainStep(), ScoreStep().bound(keys={"predictions": "oof_preds"})], label)
            for label in config.get("pipeline", {}).get("arms", ["a", "b"])]
    ...
```

Rules that keep the cache and the comparison honest:

- **One split, shared.** Build the fold plan once, upstream of every branch. Give
  the split step an `id_column` when the table has a row id, so `rows_hash` exists.
- **Reuse steps by binding, not copying.** `step.bound(name=…, keys={…})` or
  `branch([...], label)`. Each bound copy reads its own config subtree (its name).
- **Constructor arguments are for structure** (which keys, which hook); **config is
  for values you will vary** (`--set`). Both are in the signature.
- **A custom step** goes in the experiment's own package, touches the world only
  through `ctx`, declares every input, has a `StrictConfig` model, and tags outputs
  with a kind from `mlpipe.kinds` so views can render them. Fit anything that learns
  from data on the training rows only; say in the step's docstring if it is
  transductive (sees all rows) so the reader knows what the score means.
- **Model libraries stay in a backend**, never in a step.

Check the shape before running anything heavy:

```bash
mlpipe describe --pipeline experiments.<slug>
```

## 4. Run

```bash
mlpipe run --pipeline experiments.<slug> --tag <slug>-smoke --set <small sizes>   # plumbing only
mlpipe run --pipeline experiments.<slug> --tag <slug>
mlpipe run --pipeline experiments.<slug> --tag <slug>        # must be all `cached`
```

A smoke run proves plumbing and is never compared with a full run. If the second
full run is not all `cached`, something is non-deterministic: fix that before
reading any metric. Variants are further runs with `--set … --tag <slug>-<variant>`.

## 5. Compare

```bash
mlpipe compare --pipeline experiments.<slug> --runs <tag-or-id>,<tag-or-id>
```

Read the verdict line first. Only `comparable` (same `plan_hash` **and** same
`rows_hash`) supports "A beat B". On `row identity unverified` or `not comparable`,
report the numbers as separate facts and say why they cannot be ranked — never name
a winner. Branches inside one run share the split by construction; check that their
score reports carry the same two hashes anyway.

## 6. Look

```bash
mlpipe view --pipeline experiments.<slug> --runs <a>,<b> --out reports/<pipeline>/<date>-<slug>.html
```

`view` renders every kind-tagged output with the view for its kind and overlays the
runs. For a question the standard views do not answer (a latent space linked to a
timeline, a bespoke diagnostic), write a report script with the `report` skill; it
reads the same stored artifacts.

## 7. Tell the user

Lead with the answer to the claim from step 1, then the evidence: the metric for
each arm, the verdict line, the two hashes, the page path. Say what was not tested.
Nothing is promoted by an experiment; `mlpipe promote` is a separate, explicit act
(ADR-0006).
