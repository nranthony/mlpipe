---
name: report
description: Build an agent report — an HTML page of charts and tables answering a question about a pipeline's data, model or results — from stored mlpipe artifacts, optionally published as a private claude.ai page. Use when asked to visualize, explore, explain or compare features, predictions, errors, training curves or runs beyond what the MLflow UI shows.
---

# Agent report (ADR-0010)

A report reads finished artifacts and never runs or writes pipeline state. If the
question needs a new computation inside the pipeline (a new metric every run should
have), that is a step change, not a report.

## 1. Find the artifacts

```bash
uv run --no-sync mlpipe show --pipeline <name>            # human view
uv run --no-sync mlpipe show --pipeline <name> --json     # what the script parses
```

Each step's latest completed manifest, with its config, metrics, meta, and each
output's `hash`, store `path` and `format` (parquet / json / joblib / html / npy). If the
artifacts you need are missing or stale, run the pipeline first (`mlpipe run`),
never write to `store/` or `manifests/` yourself.

### Several runs

`show` without `--run` gives each step's latest manifest, which can mix runs. To read
one specific run, or to pick among several:

```bash
uv run --no-sync mlpipe runs --pipeline <name> [--json]                 # run_id, tag, metrics, plan_hash, rows_hash, holdout_hash
uv run --no-sync mlpipe show --pipeline <name> --run <id-prefix|tag> --json   # that run's steps and artifacts
```

A tag matching several runs takes the newest (a note goes to stderr). Each output
carries its hash, store `path` and `format`, as above. Cached steps carry the outputs
of the run they reused, so a run reads whole.

Before writing a script, check whether the CLI already answers it:

- `mlpipe compare --pipeline <name> --runs a,b [--out page.html]`: metrics side by side,
  the config, params and structure that differ, the steps whose computation differs,
  and the comparability verdict. `--runs X` with one run compares that run's scoring
  steps (branches) as arms.
- `mlpipe view --pipeline <name> [--runs a,b] [--out page.html]`: every kind-tagged
  output (predictions, curves, importance, attribution, embedding, assignments, graph
  edges, series, matrix, metrics) drawn with the standard view, runs overlaid.

Write a script only for a question those do not answer (a bespoke diagnostic, a view
joining several artifacts). Comparing runs needs the hashes to match: `plan_hash`
**and** `rows_hash`, and `holdout_hash` where a holdout was scored (`compare` prints the
verdict; `runs --json` and `eval_report`/`score_report` carry the hashes; a split step's
`split_rows_hash` is only an ingredient). A missing hash is "row identity unverified":
do not rank.

Useful outputs on tabular pipelines: `clean_table` / `clean_validation` (rows),
`oof_preds` (row-aligned with `clean_table`/`feature_table`; carries the plan's group
column if any), `train_history` (`fold, iteration, split, metric, value`),
`feature_importance` (`model, feature, gain`), `eval_report` (metrics, `plan_hash`,
`rows_hash`, `holdout_hash`, `curves`), `data_profile`. A `.joblib` loads with joblib;
only load ones this repo's pipelines wrote.

## 2. Write the script

`reports/<pipeline>/<YYYY-MM-DD>-<slug>.py` (gitignored). Pattern:
`reports/titanic-example/2026-10-26-survival-and-errors.py` if present, else:

```python
import json, subprocess, sys
from pathlib import Path
import polars as pl
import plotly.graph_objects as go
from mlpipe.report import table, write_report

runs = {r["step"]: r for r in json.loads(subprocess.run(
    [sys.executable, "-m", "mlpipe.cli", "show", "--pipeline", PIPELINE, "--json"],
    check=True, capture_output=True, text=True).stdout)}
oof = pl.read_parquet(runs["train"]["outputs"]["oof_preds"]["path"])
...
write_report(Path(__file__).with_suffix(".html"), "Specific Report Name",
             [{"heading": ..., "note": ..., "figure": fig, "html": table(rows)}],
             sources={"oof_preds": runs["train"]["outputs"]["oof_preds"]["hash"],
                      "fold plan": report["plan_hash"]})
```

Run it: `uv run --no-sync python reports/<pipeline>/<file>.py`.

Rules:

- `sources` names every artifact read, by full hash, and `plan_hash`, `rows_hash` and
  `holdout_hash` (where there is one) when model results appear. Comparing two runs
  whose `plan_hash`, `rows_hash` or `holdout_hash` differs (or is missing) is invalid:
  say so on the page instead of ranking them (AGENTS.md).
- Notes state what the chart shows. **Check every claim against the numbers after
  rendering** (read the tables back from the HTML or print them) before writing it.
- Chart colours: plotly defaults or mid-tone hex values that read on light and dark;
  `write_report` recolours text and grids from the page theme.
- Don't add `toImage` back; a published page cannot download files.

## 3. Show it

- Local: give the user the absolute path of the `.html`; it opens offline.
- Published (when the user wants it viewable away from the host): the page is
  already a valid Artifact fragment. Publish the `.html` with the Artifact tool
  (load `artifact-design` first if not loaded this session), icon `chart`, and a
  one-sentence description. It is private until the user shares it. Republish the
  same path to update it.
