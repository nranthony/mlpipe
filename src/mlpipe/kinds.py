"""Artifact kinds (ADR-0012): what shape an output has, so views and downstream
steps can use it without knowing the pipeline that made it.

`ctx.put(obj, key, kind=kinds.PREDICTIONS)`. Advisory: nothing checks a tag
against its shape, and a host may use a kind of its own. Stdlib only.
"""

from __future__ import annotations

TABLE = "table"              # any polars table
PREDICTIONS = "predictions"  # table: id columns, target, `prediction` (one row per scored row)
CURVES = "curves"            # json: {"<split>_<metric>": [value per iteration]}
IMPORTANCE = "importance"    # json or table: feature -> importance
ATTRIBUTION = "attribution"  # table: feature, mean and mean-absolute contribution
EMBEDDING = "embedding"      # table: id columns + e0..eN
ASSIGNMENTS = "assignments"  # table: id columns + a cluster / group label per row
GRAPH_NODES = "graph_nodes"  # table: node id + node attributes
GRAPH_EDGES = "graph_edges"  # table: source, target (+ weight)
SERIES = "series"            # table: an order column (time, index) + value columns
MATRIX = "matrix"            # table or npy: a 2-D grid with labelled axes (confusion, correlation)
ARRAY = "array"              # npy: an n-d array that is not a table (windows, latents)
METRICS = "metrics"          # json: {"metrics": {name: value}, plan_hash, rows_hash, ...}
REPORT = "report"            # html or json: for a human, not a view
MODEL = "model"              # joblib: a fitted model or transformer
SPLIT = "split"              # joblib: a FoldPlan

KNOWN = (TABLE, PREDICTIONS, CURVES, IMPORTANCE, ATTRIBUTION, EMBEDDING, ASSIGNMENTS,
         GRAPH_NODES, GRAPH_EDGES, SERIES, MATRIX, ARRAY, METRICS, REPORT, MODEL, SPLIT)
