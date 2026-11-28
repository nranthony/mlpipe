"""Artifact kinds (ADR-0012): what shape an output has, so views and downstream
steps can use it without knowing the pipeline that made it.

`ctx.put(obj, key, kind=kinds.PREDICTIONS)`. Advisory: nothing checks a tag
against its shape, and a host may use a kind of its own. Stdlib only.

The shapes below are the contract between the steps that emit a kind and the
views (`mlpipe.views`) and generic steps (score, blend) that read it.
"""

from __future__ import annotations

TABLE = "table"              # parquet: any polars table
RECORDS = "records"          # parquet: a small table meant to be read (a ranking, a summary)
# parquet: id/group columns first, then `prediction`, then the target column
# directly after it when there is one (one row per scored row; NaN = not scored)
PREDICTIONS = "predictions"
CURVES = "curves"            # parquet: fold, iteration, split, metric, value
IMPORTANCE = "importance"    # parquet: model, feature, gain
ATTRIBUTION = "attribution"  # parquet: feature, mean_abs, mean (contribution to the raw score)
EMBEDDING = "embedding"      # parquet: id/label columns first, then float columns e0..eN
ASSIGNMENTS = "assignments"  # parquet: id columns, then `cluster` (an integer label per row)
GRAPH_NODES = "graph_nodes"  # parquet: `node`, then node attributes
GRAPH_EDGES = "graph_edges"  # parquet: `source`, `target`, optional `weight`
SERIES = "series"            # parquet: the order column (time, index) first, then value columns
MATRIX = "matrix"            # parquet: a label column first, then numeric columns (or a 2-D npy)
ARRAY = "array"              # npy: an n-d array that is not a table (windows, latents)
# json: {"metrics": {name: value}, "plan_hash", "rows_hash"} and optionally "task", "target"
METRICS = "metrics"
REPORT = "report"            # html or json: for a human, not a view
MODEL = "model"              # joblib: a fitted model or transformer
SPLIT = "split"              # joblib: a FoldPlan

KNOWN = (TABLE, RECORDS, PREDICTIONS, CURVES, IMPORTANCE, ATTRIBUTION, EMBEDDING, ASSIGNMENTS,
         GRAPH_NODES, GRAPH_EDGES, SERIES, MATRIX, ARRAY, METRICS, REPORT, MODEL, SPLIT)
