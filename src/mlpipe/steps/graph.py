"""A graph over a table's rows, and its spectral embedding (work/0016 G1).

`GraphStep` builds a weighted, symmetric graph whose nodes are the rows of
`feature_table` (node i = row i), from the rows' feature vectors:

- `fuzzy` (default): UMAP's fuzzy simplicial set (McInnes, Healy and Melville
  2018), written here in numpy/scipy over an exact kNN. Each row's `k` nearest
  neighbours get membership exp(-(d - rho_i) / sigma_i), where rho_i is the
  distance to the nearest neighbour (so that neighbour has membership 1) and
  sigma_i solves sum_j exp(-(d_ij - rho_i) / sigma_i) = log2(k + 1). The
  directed memberships A are symmetrised by the fuzzy union A + A^T - A*A^T.
  This is umap-learn's convention exactly (`n_neighbors = k + 1`, the row itself
  counted; `local_connectivity=1`, `set_op_mix_ratio=1`; the same 64-step
  bisection and floor on sigma), so `umap-learn` and `fuzzy` agree.
- `knn`: the union of each row's k nearest neighbours, weight 1.
- `umap-learn`: the library's own `fuzzy_simplicial_set` (optional dependency,
  imported lazily; ADR-0014 proposes it as an extra).

`graph_edges` lists both directions of every edge (`source`, `target` row
indices), `weight` in (0, 1] and `distance` = -log(weight) (for `knn`, the metric
distance between the endpoints, since every weight is 1). `graph_nodes` holds
`node`, the configured id columns and `degree` / `strength` (edge count and
weight sum). `GraphStep(geodesic=True)` also emits `graph_distances`, the
all-pairs shortest-path matrix over `distance` (n x n npy; small graphs only).

The graph uses every row's features and no label: unsupervised, so it leaks no
target, but it is transductive. A model trained on it (GraphTrainStep) has seen
every node's features, fold validation rows included.

`SpectralEmbedStep` turns the graph into features: Laplacian eigenmaps of the
symmetric normalised Laplacian L = I - D^-1/2 W D^-1/2. The `components`
eigenvectors after the trivial one (smallest eigenvalues), mapped back by D^-1/2,
are appended as `feature_spec<i>`. Transductive as well: an eigenvector is a
property of the whole graph, so it cannot be computed for a new row; there is no
validation-table counterpart and no serving path.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import polars as pl
import scipy.sparse as sp
from pydantic import Field

from mlpipe import kinds
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult

UMAP_INSTALL = "install mlpipe's `umap` extra (umap-learn; ADR-0014 lists the commands)"
SMOOTH_K_TOLERANCE = 1e-5  # umap-learn's constants, for parity
MIN_K_DIST_SCALE = 1e-3
BISECTION_STEPS = 64
DENSE_EIGEN_MAX = 3000  # nodes: above it, a sparse (Lanczos) eigensolver


class GraphConfig(StrictConfig):
    method: Literal["fuzzy", "knn", "umap-learn"] = "fuzzy"
    k: int = Field(15, ge=1)  # neighbours besides the row itself
    metric: str = "euclidean"  # any sklearn NearestNeighbors metric
    scale: bool = True  # standardise the columns before measuring distance
    columns: list[str] | None = None  # None: every `feature_` column
    id_columns: list[str] = []  # carried into graph_nodes after `node`


# ------------------------------------------------------------------ fuzzy simplicial set


def knn(X: np.ndarray, k: int, metric: str = "euclidean") -> tuple[np.ndarray, np.ndarray]:
    """Exact (indices, distances) of each row's k + 1 nearest rows, itself included
    (umap-learn's `n_neighbors` counts the point itself), nearest first."""
    from sklearn.neighbors import NearestNeighbors

    if len(X) <= k:
        raise ValueError(f"graph: {len(X)} rows cannot each have {k} neighbours; lower k")
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, algorithm="brute").fit(X)
    dist, idx = nn.kneighbors(X)
    return idx, dist


def smooth_knn_dist(dists: np.ndarray, n_iter: int = BISECTION_STEPS) -> tuple[np.ndarray, np.ndarray]:
    """(sigma, rho) per row, as umap-learn's `smooth_knn_dist` with
    local_connectivity=1: rho = the nearest non-zero distance; sigma by bisection so
    the memberships of the row's neighbours (all columns but the first, the row
    itself) sum to log2(n_neighbors)."""
    n, n_neighbors = dists.shape
    target = np.log2(n_neighbors)
    positive = np.where(dists > 0, dists, np.inf)
    nearest = positive.min(axis=1)
    rho = np.where(np.isfinite(nearest), nearest, 0.0)
    lo, hi, mid = np.zeros(n), np.full(n, np.inf), np.ones(n)
    active = np.ones(n, dtype=bool)
    rest = dists[:, 1:]
    for _ in range(n_iter):
        d = rest - rho[:, None]
        with np.errstate(over="ignore", divide="ignore"):
            psum = np.where(d > 0, np.exp(-(d / mid[:, None])), 1.0).sum(axis=1)
        active &= np.abs(psum - target) >= SMOOTH_K_TOLERANCE
        if not active.any():
            break
        # umap-learn: too much mass -> hi = mid; too little -> lo = mid (doubling
        # while no upper bound is known); then mid = the bracket's midpoint
        over = active & (psum > target)
        under = active & (psum <= target)
        hi = np.where(over, mid, hi)
        lo = np.where(under, mid, lo)
        with np.errstate(invalid="ignore"):
            half = (lo + hi) / 2
        mid = np.where(over, half, np.where(under, np.where(np.isinf(hi), mid * 2, half), mid))
    floor = MIN_K_DIST_SCALE * np.where(rho > 0, dists.mean(axis=1), dists.mean())
    return np.maximum(mid, floor), rho


def memberships(idx: np.ndarray, dists: np.ndarray) -> sp.csr_matrix:
    """The directed fuzzy set A (row i -> its neighbours), before the union: the
    row itself 0, a neighbour at or inside rho 1, else exp(-(d - rho) / sigma)."""
    n = len(idx)
    sigma, rho = smooth_knn_dist(dists)
    d = dists - rho[:, None]
    with np.errstate(divide="ignore", over="ignore"):
        vals = np.where((d <= 0) | (sigma[:, None] == 0), 1.0, np.exp(-(d / sigma[:, None])))
    vals = np.where(idx == np.arange(n)[:, None], 0.0, vals)
    a = sp.csr_matrix((vals.ravel(), (np.repeat(np.arange(n), idx.shape[1]), idx.ravel())),
                      shape=(n, n))
    a.eliminate_zeros()
    return a


def fuzzy_union(a: sp.csr_matrix) -> sp.csr_matrix:
    """A + A^T - A*A^T (umap-learn's set_op_mix_ratio=1)."""
    at = a.T.tocsr()
    out = (a + at - a.multiply(at)).tocsr()
    out.eliminate_zeros()
    return out


def fuzzy_graph(X: np.ndarray, k: int, metric: str = "euclidean") -> sp.csr_matrix:
    idx, dists = knn(X, k, metric)
    return fuzzy_union(memberships(idx, dists))


def knn_graph(X: np.ndarray, k: int, metric: str = "euclidean") -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """(weights, distances + 1): the symmetric union of the kNN relation, weight 1.
    The distances are stored plus one so an exact duplicate (distance 0) stays an
    entry of the sparse matrix; `edges_frame` takes the one off."""
    idx, dists = knn(X, k, metric)
    n = len(idx)
    rows = np.repeat(np.arange(n), idx.shape[1])
    keep = idx.ravel() != rows
    d = sp.csr_matrix((dists.ravel()[keep] + 1.0, (rows[keep], idx.ravel()[keep])), shape=(n, n))
    d = d.maximum(d.T).tocsr()  # an edge found from one side only gets both directions
    w = sp.csr_matrix((np.ones(d.nnz), d.indices, d.indptr), shape=(n, n))
    return w, d


def umap_learn_graph(X: np.ndarray, k: int, metric: str) -> sp.csr_matrix:
    """umap-learn's `fuzzy_simplicial_set`, over exact distances as its UMAP class
    does for small data (precomputed below 4096 rows)."""
    try:
        from umap.umap_ import fuzzy_simplicial_set
    except ImportError as exc:  # optional dependency
        raise ImportError(f"graph.method='umap-learn' needs umap-learn: {UMAP_INSTALL}") from exc
    if len(X) < 4096:
        from sklearn.metrics import pairwise_distances

        X, metric = pairwise_distances(X, metric=metric), "precomputed"
    graph = fuzzy_simplicial_set(X, k + 1, np.random.RandomState(0), metric)[0]
    # umap returns float32; float64 like the builtin methods, so the edge table has one schema
    return without_diagonal(sp.csr_matrix(graph, dtype=np.float64))


def without_diagonal(a: sp.csr_matrix) -> sp.csr_matrix:
    a = (a - sp.diags(a.diagonal())).tocsr()
    a.eliminate_zeros()
    return a


# ------------------------------------------------------------------ steps


def feature_columns(df: pl.DataFrame, columns: list[str] | None, step: str) -> list[str]:
    cols = columns if columns is not None else [c for c in df.columns if c.startswith("feature_")]
    missing = [c for c in cols if c not in df.columns]
    if missing or not cols:
        raise ValueError(f"{step}: columns {missing or cols} not usable; the table has "
                         f"{df.columns[:12]}")
    return cols


def matrix_of(df: pl.DataFrame, cols: list[str], scale: bool, step: str) -> np.ndarray:
    m = df.select(cols).cast(pl.Float64).to_numpy()
    bad = [c for c, n in zip(cols, np.isnan(m).sum(axis=0), strict=True) if n]
    if bad:
        raise ValueError(f"{step}: nulls/NaN in {bad}; a distance cannot use a missing value")
    if scale:
        sd = m.std(axis=0)
        m = (m - m.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    return m


def edges_frame(w: sp.csr_matrix, d: sp.csr_matrix | None = None) -> pl.DataFrame:
    """Both directions of every edge, ordered by (source, target)."""
    coo = w.tocoo()
    order = np.lexsort((coo.col, coo.row))
    src, dst, weight = coo.row[order], coo.col[order], coo.data[order]
    dist = (np.asarray(d[src, dst]).ravel() - 1.0 if d is not None  # see knn_graph
            else -np.log(np.clip(weight, np.finfo(np.float64).tiny, 1.0)))
    return pl.DataFrame({
        "source": src.astype(np.int64), "target": dst.astype(np.int64),
        "weight": np.minimum(weight, 1.0), "distance": np.maximum(dist, 0.0),
    })


def adjacency(edges: pl.DataFrame, n: int, step: str) -> sp.csr_matrix:
    """A symmetric weight matrix from an edges table (`weight` 1 when absent;
    duplicates summed, then the larger of the two directions)."""
    for c in ("source", "target"):
        if c not in edges.columns:
            raise ValueError(f"{step}: graph_edges has no {c!r} column: {edges.columns}")
    src, dst = edges["source"].to_numpy(), edges["target"].to_numpy()
    if len(src) and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n):
        raise ValueError(f"{step}: graph_edges index nodes outside 0..{n - 1}: it is not "
                         "this table's graph")
    w = edges["weight"].to_numpy() if "weight" in edges.columns else np.ones(len(src))
    a = sp.csr_matrix((w.astype(np.float64), (src, dst)), shape=(n, n))
    return without_diagonal(a.maximum(a.T).tocsr())


class GraphStep(Step):
    name = "graph"
    inputs = ["feature_table"]
    outputs = ["graph_edges", "graph_nodes"]
    config_model = GraphConfig

    def __init__(self, geodesic: bool = False) -> None:
        self.geodesic = geodesic  # public: enters the signature
        self.outputs = [*GraphStep.outputs, *(["graph_distances"] if geodesic else [])]

    def run(self, ctx):
        cfg = GraphConfig.model_validate(ctx.config.get(self.name, {}))
        df = ctx.get("feature_table")
        missing = [c for c in cfg.id_columns if c not in df.columns]
        if missing:
            raise ValueError(f"graph: id_columns {missing} are not in the table")
        X = matrix_of(df, feature_columns(df, cfg.columns, "graph"), cfg.scale, "graph")
        dist = None
        if cfg.method == "fuzzy":
            w = fuzzy_graph(X, cfg.k, cfg.metric)
        elif cfg.method == "knn":
            w, dist = knn_graph(X, cfg.k, cfg.metric)
        else:
            w = umap_learn_graph(X, cfg.k, cfg.metric)
        edges = edges_frame(w, dist)
        a = adjacency(edges, df.height, "graph")
        nodes = pl.DataFrame([
            pl.Series("node", np.arange(df.height, dtype=np.int64)),
            *[df[c] for c in cfg.id_columns],
            pl.Series("degree", np.diff(a.indptr).astype(np.int64)),
            pl.Series("strength", np.asarray(a.sum(axis=1)).ravel()),
        ])
        outs = {
            "graph_edges": ctx.put(edges, "graph_edges", kind=kinds.GRAPH_EDGES),
            "graph_nodes": ctx.put(nodes, "graph_nodes", kind=kinds.GRAPH_NODES),
        }
        if self.geodesic:
            from scipy.sparse.csgraph import shortest_path

            lengths = sp.csr_matrix((edges["distance"].to_numpy() + 1e-12,
                                     (edges["source"].to_numpy(), edges["target"].to_numpy())),
                                    shape=(df.height, df.height))
            outs["graph_distances"] = ctx.put(shortest_path(lengths, directed=False), "graph_distances",
                                              ext="npy", kind=kinds.MATRIX)
        from scipy.sparse.csgraph import connected_components

        n_components = int(connected_components(a, directed=False)[0])
        ctx.log_meta("graph", {"method": cfg.method, "k": cfg.k, "nodes": df.height,
                               "edges": a.nnz // 2, "components": n_components})
        ctx.log_metric("graph_components", n_components)
        return StepResult(outputs=outs)


class SpectralConfig(StrictConfig):
    components: int = Field(8, ge=1)
    keep_features: bool = True  # false: the spectral columns replace the features


def laplacian_eigenmaps(a: sp.csr_matrix, components: int) -> np.ndarray:
    """(n, components): eigenvectors of the normalised Laplacian with the smallest
    eigenvalues after the first, each times D^-1/2 (the random-walk form). Signs are
    fixed (largest |entry| positive) so the embedding is deterministic."""
    n = a.shape[0]
    if components + 1 > n:
        raise ValueError(f"spectral: {n} nodes cannot give {components} components")
    from scipy.sparse.csgraph import connected_components

    parts = connected_components(a, directed=False)[0]
    if parts > 1:
        # each extra component adds a trivial eigenvector; the leading coordinates would
        # then be component indicators in a basis that is not unique
        raise ValueError(f"spectral: the graph has {parts} disconnected components, so its "
                         "leading eigenvectors only say which component a row is in (and are "
                         "not unique). Raise graph.k until `graph_components` is 1")
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.where(deg > 0, deg, 1.0)), 0.0)
    norm = sp.diags(inv_sqrt) @ a @ sp.diags(inv_sqrt)  # I - L: largest eigenvalues wanted
    if n <= DENSE_EIGEN_MAX:
        _, vecs = np.linalg.eigh(norm.toarray())
        vecs = vecs[:, ::-1][:, 1:components + 1]
    else:
        from scipy.sparse.linalg import eigsh

        vals, vecs = eigsh(norm, k=components + 1, which="LA", v0=np.sqrt(deg + 1.0))
        vecs = vecs[:, np.argsort(-vals)][:, 1:components + 1]
    emb = vecs * inv_sqrt[:, None]
    emb /= np.where(np.linalg.norm(emb, axis=0) > 0, np.linalg.norm(emb, axis=0), 1.0) / np.sqrt(n)
    flip = np.sign(emb[np.abs(emb).argmax(axis=0), np.arange(emb.shape[1])])
    return emb * np.where(flip == 0, 1.0, flip)


class SpectralEmbedStep(Step):
    """Laplacian eigenmaps as features. TRANSDUCTIVE: the eigenvectors describe
    the whole graph built from every row (fold validation rows included); there
    is no way to embed a new row, so a model trained on these columns cannot be
    served by `predict`/`register`."""

    name = "spectral"
    inputs = ["graph_edges", "feature_table"]
    outputs = ["spectral_table", "spectral_embedding"]
    config_model = SpectralConfig

    def run(self, ctx):
        cfg = SpectralConfig.model_validate(ctx.config.get(self.name, {}))
        df = ctx.get("feature_table")
        a = adjacency(ctx.get("graph_edges"), df.height, "spectral")
        emb = laplacian_eigenmaps(a, cfg.components).astype(np.float32)
        feats = [c for c in df.columns if c.startswith("feature_")]
        spec = pl.from_numpy(emb, schema={f"feature_spec{i}": pl.Float32 for i in range(emb.shape[1])})
        if any(c in df.columns for c in spec.columns):
            raise ValueError("spectral: the table already has feature_spec columns")
        table = (df if cfg.keep_features else df.drop(feats)).hstack(spec)
        embedding = df.drop(feats).hstack(
            pl.from_numpy(emb, schema={f"e{i}": pl.Float32 for i in range(emb.shape[1])}))
        ctx.log_meta("spectral", {"components": cfg.components, "nodes": df.height,
                                  "keep_features": cfg.keep_features})
        return StepResult(outputs={
            "spectral_table": ctx.put(table, "spectral_table", kind=kinds.TABLE),
            "spectral_embedding": ctx.put(embedding, "spectral_embedding", kind=kinds.EMBEDDING),
        })
