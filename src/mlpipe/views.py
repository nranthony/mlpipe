"""Views: kind -> figures (ADR-0012). `mlpipe view` renders every kind-tagged
output of the chosen runs through `VIEWS`, overlaying the runs where that is
meaningful, so an agent never hand-writes a plot for a standard result shape.

    view(frames: dict[run_label, obj], **opts) -> list[(heading, plotly Figure)]

`obj` is what the store loads for the artifact (a polars frame, a numpy array
or a parsed json dict). Views read the shapes documented in `mlpipe.kinds`,
raise `ValueError` on a frame that does not match, and ignore options they do
not use (`top`, `color`). Nothing is plotted from a whole large frame: rows are
sampled with a fixed seed, so the same artifact always draws the same page.
plotly is imported inside functions (the CLI must stay cheap to import).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl

from mlpipe import kinds
from mlpipe.steps.charts import PALETTE

MAX_POINTS = 5000  # per trace: a browser page is not a data store
# A parquet artifact with more rows than this is read as an even thinning (every nth
# row, lazily) instead of whole: a 2 GB table must not be loaded to draw 5,000 points.
MAX_ROWS_READ = 500_000
SEED = 0
TOP = 20
MAX_MATRIX = 300  # heatmap side, in cells
MAX_CATEGORIES = 20

# Metric names that are counts or bookkeeping, not scores: bars of them dwarf the
# real metrics, and "best" is meaningless for them. Matched by `_`/`.`/`@` token, not
# only at the start, so `val_n_eras` and `step.n_rows` are caught. Use `.search`.
NON_SCORE = re.compile(r"(^|[._@])(n|best_iteration|final_iteration)(?=[._@]|$)")

Figure = Any
Sections = list[tuple[str, Figure]]


def _color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def read_for_view(path, max_rows: int | None = None) -> tuple[pl.DataFrame, str]:
    """(table, note) for a parquet artifact: whole when it has at most `max_rows`
    rows, else one row in n, evenly spaced, read lazily. The note says what was done ("" for a
    whole read). `max_rows` defaults to MAX_ROWS_READ, looked up at call time."""
    limit = MAX_ROWS_READ if max_rows is None else max_rows
    scan = pl.scan_parquet(path)
    total = scan.select(pl.len()).collect().item()
    if total <= limit:
        return scan.collect(), ""
    every = -(-total // limit)
    thinned = scan.gather_every(every).collect()
    return thinned, (f"1 row in {every} read ({thinned.height:,} of {total:,}); "
                     "anything computed here is from those rows")


def sample(df: pl.DataFrame, n: int = MAX_POINTS) -> pl.DataFrame:
    """At most `n` rows, drawn with a fixed seed."""
    return df if df.height <= n else df.sample(n=n, seed=SEED)


def _thin(a: np.ndarray, n: int = MAX_POINTS) -> np.ndarray:
    """Evenly spaced positions, order kept: for curves and series, where random
    sampling would scramble the line."""
    if len(a) <= n:
        return a
    return a[np.linspace(0, len(a) - 1, n).astype(int)]


def _num(df: pl.DataFrame, col: str) -> np.ndarray:
    """A column as float64, null and non-numeric as NaN."""
    return df[col].cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()


def _need(df: pl.DataFrame, *cols: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing column(s) {missing}; has {df.columns[:12]}")


# ------------------------------------------------------------------ predictions


def _target_column(df: pl.DataFrame) -> str | None:
    """The `predictions` shape puts the target directly after `prediction`."""
    _need(df, "prediction")
    i = df.columns.index("prediction")
    return df.columns[i + 1] if i + 1 < df.width else None


def _pairs(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """(prediction, target) with unscored rows (NaN) dropped; target None if absent."""
    p, target = _num(df, "prediction"), _target_column(df)
    if target is None:
        return p[np.isfinite(p)], None
    y = _num(df, target)
    keep = np.isfinite(p) & np.isfinite(y)
    if not keep.any() and np.isfinite(p).any():  # a non-numeric column after prediction
        return p[np.isfinite(p)], None
    return p[keep], y[keep]


def _roc(y: np.ndarray, p: np.ndarray):
    """(fpr, tpr, auc), ties in the score merged; None if one class only."""
    order = np.argsort(-p, kind="stable")
    ps, ys = p[order], y[order]
    tps, fps = np.cumsum(ys), np.cumsum(1 - ys)
    if tps[-1] == 0 or fps[-1] == 0:
        return None
    last = np.r_[np.where(np.diff(ps) != 0)[0], len(ps) - 1]  # end of each tie run
    tpr, fpr = np.r_[0.0, tps[last] / tps[-1]], np.r_[0.0, fps[last] / fps[-1]]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    return fpr, tpr, auc


def _binned(arrays: list[np.ndarray], bins: int = 40):
    """Histogram counts on shared edges, so overlays line up and the page holds
    `bins` numbers per run, not every residual."""
    filled = [a for a in arrays if len(a)]
    if not filled:  # min() of nothing would be a bare crash; the page lists the reason
        raise ValueError("nothing to bin: no finite values")
    lo, hi = min(a.min() for a in filled), max(a.max() for a in filled)
    edges = np.linspace(lo, hi if hi > lo else lo + 1.0, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, [np.histogram(a, bins=edges)[0] for a in arrays]


def predictions_view(frames: dict[str, pl.DataFrame], **opts) -> Sections:
    import plotly.graph_objects as go

    data = {label: _pairs(df) for label, df in frames.items()}
    empty = [label for label, (p, _) in data.items() if len(p) == 0]  # all-NaN predictions
    if len(empty) == len(data):
        raise ValueError(f"no finite predictions in {empty}: nothing to draw")
    if empty:
        data = {label: pair for label, pair in data.items() if label not in empty}
        sections = predictions_view({label: frames[label] for label in data}, **opts)
        head, fig = sections[0]
        return [(f"{head} (not drawn, no finite predictions: {empty})", fig), *sections[1:]]
    ys = [y for _, y in data.values() if y is not None]
    binary = len(ys) == len(data) and all(len(y) and np.isin(y, (0, 1)).all() for y in ys)
    if binary:
        roc, calib = go.Figure(), go.Figure()
        for i, (label, (p, y)) in enumerate(data.items()):
            curve = _roc(y, p)
            if curve is not None:
                fpr, tpr, auc = curve
                idx = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), MAX_POINTS)).astype(int))
                roc.add_trace(go.Scatter(x=fpr[idx], y=tpr[idx], name=f"{label} (AUC {auc:.3f})",
                                         line={"color": _color(i)}))
            bins = [b for b in np.array_split(np.argsort(p), 10) if len(b)]
            calib.add_trace(go.Scatter(x=[p[b].mean() for b in bins], y=[y[b].mean() for b in bins],
                                       name=label, mode="lines+markers", line={"color": _color(i)}))
        diag = {"x": [0, 1], "y": [0, 1], "showlegend": False, "line": {"dash": "dot", "color": "#9aa5b1"}}
        roc.add_trace(go.Scatter(**diag))
        calib.add_trace(go.Scatter(**diag))
        roc.update_layout(xaxis_title="false positive rate", yaxis_title="true positive rate", height=420)
        calib.update_layout(xaxis_title="mean predicted probability (10 quantile bins)",
                            yaxis_title="observed rate", height=420)
        return [("ROC", roc), ("Calibration", calib)]
    if ys and len(ys) == len(data):
        fit, resid = go.Figure(), go.Figure()
        for i, (label, (p, y)) in enumerate(data.items()):
            idx = np.sort(np.random.default_rng(SEED).choice(len(p), min(len(p), MAX_POINTS), replace=False))
            fit.add_trace(go.Scattergl(x=y[idx], y=p[idx], mode="markers", name=label,
                                       marker={"color": _color(i), "size": 4, "opacity": 0.5}))
        lo = min(float(y.min()) for y in ys)
        hi = max(float(y.max()) for y in ys)
        fit.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], showlegend=False,
                                 line={"dash": "dot", "color": "#9aa5b1"}))
        fit.update_layout(xaxis_title="actual", yaxis_title="predicted", height=420)
        centers, counts = _binned([p - y for p, y in data.values()])
        for i, (label, c) in enumerate(zip(data, counts, strict=True)):
            resid.add_trace(go.Bar(x=centers, y=c, name=label, opacity=0.6, marker_color=_color(i)))
        resid.update_layout(barmode="overlay", xaxis_title="prediction - actual", height=350)
        return [("Predicted vs actual", fit), ("Residuals", resid)]
    # no usable target in some run: the prediction distribution is all there is to show
    hist = go.Figure()
    centers, counts = _binned([p for p, _ in data.values()])
    for i, (label, c) in enumerate(zip(data, counts, strict=True)):
        hist.add_trace(go.Bar(x=centers, y=c, name=label, opacity=0.6, marker_color=_color(i)))
    hist.update_layout(barmode="overlay", xaxis_title="prediction", height=350)
    return [("Prediction distribution (no target column)", hist)]


# ------------------------------------------------------------------ curves


def curves_view(frames: dict[str, pl.DataFrame], **opts) -> Sections:
    """One figure per metric: the fold-mean curve per split, one colour per run."""
    import plotly.graph_objects as go

    for df in frames.values():
        _need(df, "iteration", "split", "metric", "value")
    metrics = list(dict.fromkeys(m for df in frames.values() for m in df["metric"].to_list()))
    out: Sections = []
    for metric in metrics:
        fig = go.Figure()
        for i, (label, df) in enumerate(frames.items()):
            for split, dash in (("train", "dot"), ("valid", "solid")):
                s = (df.filter((pl.col("metric") == metric) & (pl.col("split") == split))
                     .group_by("iteration").agg(pl.col("value").mean()).sort("iteration"))
                if s.height:
                    keep = np.unique(np.linspace(0, s.height - 1, min(s.height, MAX_POINTS)).astype(int))
                    fig.add_trace(go.Scatter(
                        x=s["iteration"].to_numpy()[keep], y=s["value"].to_numpy()[keep],
                        name=f"{label} {split}", line={"color": _color(i), "dash": dash}))
        fig.update_layout(xaxis_title="iteration", yaxis_title=f"{metric} (fold mean)", height=380)
        out.append((f"Training curves: {metric}", fig))
    return out


# ------------------------------------------------------------------ importance, attribution


def _grouped_bars(by_run: dict[str, pl.DataFrame], label_col: str, value_col: str,
                  top: int, xtitle: str) -> Figure:
    """Horizontal grouped bars: the `top` features by their best value in any run."""
    import plotly.graph_objects as go

    best: dict[str, float] = {}
    for df in by_run.values():
        for f, v in zip(df[label_col].to_list(), df[value_col].to_list(), strict=True):
            best[f] = max(best.get(f, float("-inf")), float(v))
    keep = sorted(best, key=best.get, reverse=True)[:top][::-1]  # largest on top
    fig = go.Figure()
    for i, (label, df) in enumerate(by_run.items()):
        values = dict(zip(df[label_col].to_list(), df[value_col].to_list(), strict=True))
        fig.add_trace(go.Bar(x=[values.get(f) for f in keep], y=keep, orientation="h", name=label,
                             marker_color=_color(i)))
    fig.update_layout(barmode="group", xaxis_title=xtitle, height=max(320, 18 * len(keep) * len(by_run) + 100))
    return fig


def importance_view(frames: dict[str, pl.DataFrame], top: int = TOP, **opts) -> Sections:
    """Mean gain over the fold models (the `full` model only when it is all there is)."""
    by_run = {}
    for label, df in frames.items():
        _need(df, "model", "feature", "gain")
        folds = df.filter(pl.col("model") != "full")
        by_run[label] = (folds if folds.height else df).group_by("feature").agg(pl.col("gain").mean())
    by_run = {label: df for label, df in by_run.items() if df.height}
    if not by_run:  # a backend with no importances (an MLP, a GRU) emits an empty table
        return []
    return [("Feature importance (gain)", _grouped_bars(by_run, "feature", "gain", top, "gain"))]


def attribution_view(frames: dict[str, pl.DataFrame], top: int = TOP, **opts) -> Sections:
    for df in frames.values():
        _need(df, "feature", "mean_abs")
    return [(f"Attribution: top {top} by mean |contribution|",
             _grouped_bars(frames, "feature", "mean_abs", top, "mean |contribution|"))]


# ------------------------------------------------------------------ embedding


def pca2(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n x 2 coordinates, explained-variance ratio of the two axes), by SVD of the
    centred matrix: no sklearn needed."""
    xc = x - x.mean(axis=0)
    _, s, vt = np.linalg.svd(xc, full_matrices=False)
    total = float((s ** 2).sum()) or 1.0
    return xc @ vt[:2].T, (s[:2] ** 2) / total


def _e_columns(df: pl.DataFrame) -> list[str]:
    cols = [c for c in df.columns if re.fullmatch(r"e\d+", c)]
    if len(cols) < 2:
        raise ValueError(f"an embedding needs columns e0, e1, ...; found {cols}")
    return sorted(cols, key=lambda c: int(c[1:]))


def embedding_view(frames: dict[str, pl.DataFrame], color: str | None = None, **opts) -> Sections:
    """One PCA scatter per run (axes of different embeddings are not comparable, so
    runs are not overlaid). `color` names a column: numeric (many values) draws a
    scale, anything else one trace per category; missing, no colour."""
    import plotly.graph_objects as go

    out: Sections = []
    for label, df in frames.items():
        cols = _e_columns(df)
        x = df.select(cols).cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
        keep = np.isfinite(x).all(axis=1)
        df, x = df.filter(pl.Series(keep)), x[keep]
        if len(x) > MAX_POINTS:
            idx = np.sort(np.random.default_rng(SEED).choice(len(x), MAX_POINTS, replace=False))
            df, x = df[idx], x[idx]
        xy, var = pca2(x)
        fig, heading = go.Figure(), f"Embedding PCA: {label}"
        col = color  # loop-local: one run lacking the column must not uncolour the next
        if col and col not in df.columns:
            heading += f" (no column {col!r}: uncoloured)"
            col = None
        series = df[col] if col else None
        if series is not None and series.dtype.is_numeric() and series.n_unique() > MAX_CATEGORIES:
            fig.add_trace(go.Scattergl(x=xy[:, 0], y=xy[:, 1], mode="markers", name=label,
                                       marker={"color": series.to_numpy(), "colorscale": "Viridis",
                                               "size": 4, "opacity": 0.7, "showscale": True,
                                               "colorbar": {"title": col}}))
        elif series is not None:
            names = series.cast(pl.Utf8).fill_null("null").to_numpy()
            uniq, cnt = np.unique(names, return_counts=True)
            top = [str(v) for v in uniq[np.argsort(-cnt, kind="stable")][:MAX_CATEGORIES]]
            for j, cat in enumerate(top):
                m = names == cat
                fig.add_trace(go.Scattergl(x=xy[m, 0], y=xy[m, 1], mode="markers", name=str(cat),
                                           marker={"color": _color(j), "size": 4, "opacity": 0.7}))
            other = ~np.isin(names, top)
            if other.any():
                fig.add_trace(go.Scattergl(x=xy[other, 0], y=xy[other, 1], mode="markers", name="other",
                                           marker={"color": "#c5ccd3", "size": 4, "opacity": 0.5}))
        else:
            fig.add_trace(go.Scattergl(x=xy[:, 0], y=xy[:, 1], mode="markers", name=label,
                                       marker={"color": PALETTE[0], "size": 4, "opacity": 0.6}))
        fig.update_layout(xaxis_title=f"PC1 ({var[0]:.0%})", yaxis_title=f"PC2 ({var[1]:.0%})", height=500)
        out.append((heading, fig))
    return out


# ------------------------------------------------------------------ assignments


def _composition_column(df: pl.DataFrame) -> str | None:
    """The first non-cluster label column with few distinct values: an id column
    (one value per row) would make a heatmap of nothing."""
    for c in df.columns:
        if c != "cluster" and df[c].dtype in (pl.Utf8, pl.Categorical, pl.Boolean) and df[c].n_unique() <= 50:
            return c
    return None


def assignments_view(frames: dict[str, pl.DataFrame], **opts) -> Sections:
    import plotly.graph_objects as go

    for df in frames.values():
        _need(df, "cluster")
    sizes = go.Figure()
    for i, (label, df) in enumerate(frames.items()):
        s = df.group_by("cluster").len().sort("cluster")
        sizes.add_trace(go.Bar(x=[str(c) for c in s["cluster"].to_list()], y=s["len"].to_list(),
                               name=label, marker_color=_color(i)))
    sizes.update_layout(barmode="group", xaxis_title="cluster", yaxis_title="rows", height=360)
    out: Sections = [("Cluster sizes", sizes)]
    for label, df in frames.items():
        col = _composition_column(df)
        if col is None:
            continue
        counts = df.group_by(["cluster", col]).len()
        cats = df.group_by(col).len().sort("len", descending=True).head(30)[col].to_list()
        clusters = sorted(df["cluster"].unique().to_list())
        lookup = {(r["cluster"], r[col]): r["len"] for r in counts.iter_rows(named=True)}
        totals = {c: sum(lookup.get((c, k), 0) for k in cats) or 1 for c in clusters}
        z = [[lookup.get((c, k), 0) / totals[c] for k in cats] for c in clusters]
        fig = go.Figure(go.Heatmap(z=z, x=[str(k) for k in cats], y=[str(c) for c in clusters],
                                   colorscale="Blues", colorbar={"title": "share of cluster"}))
        fig.update_layout(xaxis_title=col, yaxis_title="cluster", yaxis_type="category", height=420)
        out.append((f"Cluster composition by {col}: {label}", fig))
    return out


# ------------------------------------------------------------------ graph_edges


MAX_ADJACENCY_NODES = 200


def graph_edges_view(frames: dict[str, pl.DataFrame], **opts) -> Sections:
    """Adjacency heatmap per run up to 200 nodes; above that, the degree
    distribution (binned, runs overlaid)."""
    import plotly.graph_objects as go

    degrees: dict[str, np.ndarray] = {}
    out: Sections = []
    for label, df in frames.items():
        _need(df, "source", "target")
        nodes = pl.concat([df["source"], df["target"]]).unique().sort().to_list()
        if len(nodes) <= MAX_ADJACENCY_NODES:
            w = pl.col("weight") if "weight" in df.columns else pl.lit(1.0)
            agg = df.group_by(["source", "target"]).agg(w.sum().alias("w"))
            pos = {n: i for i, n in enumerate(nodes)}
            z = np.zeros((len(nodes), len(nodes)))
            for r in agg.iter_rows(named=True):
                z[pos[r["source"]], pos[r["target"]]] = r["w"]
            fig = go.Figure(go.Heatmap(z=z, x=[str(n) for n in nodes], y=[str(n) for n in nodes],
                                       colorscale="Blues", colorbar={"title": "weight"}))
            fig.update_layout(xaxis_title="target", yaxis_title="source", yaxis_autorange="reversed",
                              xaxis_type="category", yaxis_type="category", height=600)
            out.append((f"Adjacency: {label} ({len(nodes)} nodes, {df.height} edges)", fig))
        else:
            deg = pl.concat([df["source"], df["target"]]).value_counts()["count"].to_numpy()
            degrees[label] = deg
    if degrees:
        fig = go.Figure()
        centers, counts = _binned([d.astype(float) for d in degrees.values()])
        for i, (label, c) in enumerate(zip(degrees, counts, strict=True)):
            fig.add_trace(go.Bar(x=centers, y=c, name=label, opacity=0.6, marker_color=_color(i)))
        fig.update_layout(barmode="overlay", xaxis_title="degree", yaxis_title="nodes",
                          yaxis_type="log", height=380)
        out.append((f"Degree distribution (graphs over {MAX_ADJACENCY_NODES} nodes)", fig))
    return out


# ------------------------------------------------------------------ series, matrix


def series_view(frames: dict[str, pl.DataFrame], **opts) -> Sections:
    """Lines: the first column is the order, every numeric column after it a line
    (at most 12 per run), decimated evenly past 5,000 points. A table with several
    rows per order value (a panel: one row per entity and time) is drawn as the mean
    over those rows at each order value, and the heading says so: a line through
    every entity's rows would zig-zag between them."""
    import plotly.graph_objects as go

    fig = go.Figure()
    k = 0
    pooled = []
    for label, df in frames.items():
        order = df.columns[0]
        values = [c for c in df.columns[1:] if df[c].dtype.is_numeric()][:12]
        if not values:
            raise ValueError(f"series has no numeric value columns after {order!r}")
        if df[order].n_unique() < df.height:
            pooled.append(label)
            df = df.group_by(order).agg(pl.col(values).mean())
        df = df.sort(order)
        keep = _thin(np.arange(df.height))
        x = df[order].to_numpy()[keep]
        for c in values:
            name = c if len(frames) == 1 else f"{label}: {c}"
            fig.add_trace(go.Scatter(x=x, y=df[c].to_numpy()[keep], name=name, mode="lines",
                                     line={"color": _color(k), "width": 1.5}))
            k += 1
    fig.update_layout(xaxis_title=next(iter(frames.values())).columns[0], height=420)
    heading = "Series" + (f" (mean over the rows at each order value: {', '.join(pooled)})" if pooled else "")
    return [(heading, fig)]


def _matrix_of(obj: Any) -> tuple[np.ndarray, list[str] | None, list[str]]:
    """(2-D array, row labels or None, column names) from a parquet or a 2-D npy."""
    if isinstance(obj, np.ndarray):
        if obj.ndim != 2:
            raise ValueError(f"a matrix is 2-D; this array is {obj.ndim}-D")
        return obj.astype(float), None, [str(i) for i in range(obj.shape[1])]
    first = obj.columns[0]
    labelled = not obj[first].dtype.is_numeric()
    cols = [c for c in obj.columns[1:] if obj[c].dtype.is_numeric()] if labelled \
        else [c for c in obj.columns if obj[c].dtype.is_numeric()]
    rows = [str(v) for v in obj[first].to_list()] if labelled else None
    return obj.select(cols).to_numpy().astype(float), rows, cols


def matrix_view(frames: dict[str, Any], **opts) -> Sections:
    """A heatmap per run; a side over 300 cells is decimated evenly."""
    import plotly.graph_objects as go

    out: Sections = []
    for label, obj in frames.items():
        z, rows, cols = _matrix_of(obj)
        ri, ci = _thin(np.arange(z.shape[0]), MAX_MATRIX), _thin(np.arange(z.shape[1]), MAX_MATRIX)
        diverging = bool((z < 0).any())
        # zmid=0 keeps white at zero: otherwise the scale centres on the data midpoint
        # and a positive value can read as negative
        fig = go.Figure(go.Heatmap(
            z=z[np.ix_(ri, ci)], x=[cols[i] for i in ci],
            y=[rows[i] for i in ri] if rows else [str(i) for i in ri],
            colorscale="RdBu_r" if diverging else "Blues", **({"zmid": 0} if diverging else {})))
        fig.update_layout(yaxis_autorange="reversed", xaxis_type="category", yaxis_type="category",
                          height=600)
        note = "" if (len(ri), len(ci)) == z.shape else f" (every nth of {z.shape[0]} x {z.shape[1]})"
        out.append((f"Matrix: {label}{note}", fig))
    return out


# ------------------------------------------------------------------ metrics


def metrics_figure(by_run: dict[str, dict[str, float]]) -> Figure:
    """Grouped bars, one group per metric, one bar per run. Count-like metrics
    (NON_SCORE) are left out: they are in the table, and would flatten the rest."""
    import plotly.graph_objects as go

    names = [m for m in dict.fromkeys(k for d in by_run.values() for k in d) if not NON_SCORE.search(m)]
    fig = go.Figure()
    for i, (label, d) in enumerate(by_run.items()):
        fig.add_trace(go.Bar(x=names, y=[d.get(m) for m in names], name=label, marker_color=_color(i)))
    fig.update_layout(barmode="group", yaxis_title="value", height=420)
    return fig


def metrics_view(frames: dict[str, dict], **opts) -> Sections:
    by_run = {}
    for label, obj in frames.items():
        m = obj.get("metrics") if isinstance(obj, dict) else None
        if not isinstance(m, dict):
            raise TypeError("a metrics artifact is json {'metrics': {name: value}, ...}")
        by_run[label] = {k: float(v) for k, v in m.items() if isinstance(v, int | float)}
    return [("Metrics", metrics_figure(by_run))]


# ------------------------------------------------------------------ records

MAX_TABLE_ROWS = 50


def records_view(frames: dict[str, pl.DataFrame], **opts) -> Sections:
    """The first rows of each table, as written (a ranking shows its top)."""
    import plotly.graph_objects as go

    out: Sections = []
    for label, df in frames.items():
        head = df.head(MAX_TABLE_ROWS)
        cells = [[f"{v:.4g}" if isinstance(v, float) else ("" if v is None else str(v))
                  for v in head[c].to_list()] for c in head.columns]
        fig = go.Figure(go.Table(header={"values": head.columns, "align": "left"},
                                 cells={"values": cells, "align": "left"}))
        fig.update_layout(height=min(700, 80 + 24 * (head.height + 1)), margin={"t": 10, "b": 10})
        note = "" if df.height <= MAX_TABLE_ROWS else f" (first {MAX_TABLE_ROWS} of {df.height} rows)"
        out.append((f"Table: {label}{note}", fig))
    return out


# ------------------------------------------------------------------ registry

# Kinds whose outputs are drawn one output key at a time (runs still overlaid):
# different series or tables of one run share no axes worth overlaying.
PER_KEY = (kinds.SERIES, kinds.RECORDS)

VIEWS: dict[str, Callable[..., Sections]] = {
    kinds.PREDICTIONS: predictions_view,
    kinds.CURVES: curves_view,
    kinds.IMPORTANCE: importance_view,
    kinds.ATTRIBUTION: attribution_view,
    kinds.EMBEDDING: embedding_view,
    kinds.ASSIGNMENTS: assignments_view,
    kinds.GRAPH_EDGES: graph_edges_view,
    kinds.SERIES: series_view,
    kinds.MATRIX: matrix_view,
    kinds.METRICS: metrics_view,
    kinds.RECORDS: records_view,
}
