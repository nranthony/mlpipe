"""work/0016 G1-G3: the fuzzy (UMAP) graph, spectral embedding, the GraphSAGE and
ChebNet node models, GraphTrainStep and the `demo-graph` pipeline end to end."""

from __future__ import annotations

import json
import pickle

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp
from typer.testing import CliRunner

from mlpipe import kinds
from mlpipe.cli import app
from mlpipe.core.manifest import ManifestLog
from mlpipe.core.pipeline import Pipeline
from mlpipe.core.store import LocalCasStore
from mlpipe.steps import demo_graph
from mlpipe.steps.graph import (
    GraphStep,
    SpectralEmbedStep,
    edges_frame,
    fuzzy_graph,
    knn,
    knn_graph,
    laplacian_eigenmaps,
    memberships,
    smooth_knn_dist,
)
from mlpipe.steps.graph_train import GraphTrainConfig, GraphTrainStep
from mlpipe.steps.groupcv import GroupKFoldConfig, build_group_plan
from mlpipe.steps.score import ScoreStep
from mlpipe.steps.train import TrainStep

# --------------------------------------------------------------------------- helpers


def _run(tmp_path, steps, seeds: dict, config: dict | None = None):
    store = LocalCasStore(tmp_path / "store")
    seeded = [store.save(obj, key, ext=ext) for key, (obj, ext) in seeds.items()]
    result = Pipeline(steps, store, tmp_path / "manifests", config or {}).run(seeds=seeded)
    return result, store


def _load(result, store, key):
    return store.load(result["artifacts"][key].content_hash)


def _manifest(result, step):
    return next(m for m in result["manifests"] if m["step"] == step)


def _points(n=60, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0], [0.0, 6.0, 0.0]])
    return centers[rng.integers(0, 3, n)] + rng.normal(size=(n, 3))


def _nodes(n=80, seed=0):
    return demo_graph.make_nodes(demo_graph.MakeNodesConfig(nodes=n, features=12, seed=seed))


def _edges(df: pl.DataFrame, k=8) -> pl.DataFrame:
    feats = [c for c in df.columns if c.startswith("feature_")]
    return edges_frame(fuzzy_graph(df.select(feats).to_numpy(), k))


FAST = {"hidden": 8, "epochs": 30, "threads": 1}

# --------------------------------------------------------------------------- fuzzy graph (acceptance 4)


def test_work0016_fuzzy_graph_symmetric_weights_in_unit_interval():
    w = fuzzy_graph(_points(), k=10)
    assert abs(w - w.T).max() < 1e-12
    assert w.diagonal().sum() == 0
    assert w.data.min() > 0 and w.data.max() <= 1.0
    assert (np.diff(w.indptr) >= 10).all()  # every row keeps at least its own k neighbours


def test_work0016_nearest_neighbour_has_membership_one_before_the_union():
    X = _points()
    idx, dists = knn(X, 10)
    assert (idx[:, 0] == np.arange(len(X))).all() and (dists[:, 0] == 0).all()  # itself first
    a = memberships(idx, dists).toarray()
    assert np.allclose(a[np.arange(len(X)), idx[:, 1]], 1.0)
    assert (a.max(axis=1) == 1.0).all() and np.diag(a).sum() == 0
    # sigma solves umap-learn's target: the neighbours' memberships sum to log2(k + 1)
    assert np.allclose(a.sum(axis=1), np.log2(11), atol=1e-4)
    sigma, rho = smooth_knn_dist(dists)
    assert np.allclose(rho, dists[:, 1]) and (sigma > 0).all()
    union = fuzzy_graph(X, 10).toarray()
    assert np.allclose(union, a + a.T - a * a.T)


def test_work0016_fuzzy_graph_matches_umap_learn():
    pytest.importorskip("umap")
    from mlpipe.steps.graph import umap_learn_graph

    X = _points(120, seed=3)
    ours, theirs = fuzzy_graph(X, 10), umap_learn_graph(X, 10, "euclidean")
    assert np.allclose(ours.toarray(), theirs.toarray(), atol=1e-4)


def test_work0016_knn_graph_is_the_unweighted_union():
    X = _points()
    w, d = knn_graph(X, 5)
    edges = edges_frame(w, d)
    assert set(edges["weight"].unique().to_list()) == {1.0}
    pairs = set(zip(edges["source"].to_list(), edges["target"].to_list(), strict=True))
    assert all((t, s) in pairs for s, t in pairs)
    first = edges.row(0, named=True)
    assert first["distance"] == pytest.approx(np.linalg.norm(X[first["source"]] - X[first["target"]]))


def test_work0016_graph_step_outputs_and_geodesic(tmp_path):
    df = _nodes(50)
    result, store = _run(tmp_path, [GraphStep(geodesic=True)], {"feature_table": (df, "parquet")},
                         {"graph": {"k": 6, "id_columns": ["node_id"]}})
    edges, nodes = _load(result, store, "graph_edges"), _load(result, store, "graph_nodes")
    assert edges.columns == ["source", "target", "weight", "distance"]
    assert np.allclose(edges["distance"].to_numpy(), -np.log(edges["weight"].to_numpy()))
    assert nodes.columns == ["node", "node_id", "degree", "strength"]
    assert nodes["degree"].sum() == edges.height and (nodes["degree"] >= 6).all()
    geo = _load(result, store, "graph_distances")
    assert geo.shape == (50, 50) and np.allclose(geo, geo.T) and np.allclose(np.diag(geo), 0)
    m = _manifest(result, "graph")
    assert m["kinds"] == {"graph_edges": kinds.GRAPH_EDGES, "graph_nodes": kinds.GRAPH_NODES,
                          "graph_distances": kinds.MATRIX}
    assert m["meta"]["graph"]["nodes"] == 50
    assert GraphStep().outputs == ["graph_edges", "graph_nodes"]  # no matrix unless asked
    with pytest.raises(ValueError, match="cannot each have"):
        _run(tmp_path / "k", [GraphStep()], {"feature_table": (df.head(5), "parquet")},
             {"graph": {"k": 6}})


def test_work0016_umap_learn_method_names_the_install_when_missing(tmp_path):
    try:
        import umap  # noqa: F401
        pytest.skip("umap-learn is installed")
    except ImportError:
        pass
    with pytest.raises(ImportError, match="umap-learn"):
        _run(tmp_path, [GraphStep()], {"feature_table": (_nodes(30), "parquet")},
             {"graph": {"method": "umap-learn", "k": 5}})


# --------------------------------------------------------------------------- spectral


def _two_cliques(n=6) -> pl.DataFrame:
    pairs = [(i, j) for block in (range(n), range(n, 2 * n)) for i in block for j in block if i != j]
    pairs.append((0, n))  # a weak bridge keeps the graph connected
    pairs.append((n, 0))
    src, dst = zip(*pairs, strict=True)
    weight = [1.0] * (len(pairs) - 2) + [0.01, 0.01]
    return pl.DataFrame({"source": src, "target": dst, "weight": weight})


def test_work0016_laplacian_eigenmaps_separate_two_communities():
    edges = _two_cliques()
    a = sp.csr_matrix((edges["weight"].to_numpy(), (edges["source"], edges["target"])), shape=(12, 12))
    emb = laplacian_eigenmaps(a, 2)
    first = emb[:, 0]
    assert (np.sign(first[:6]) != np.sign(first[6:].mean())).all()  # Fiedler vector splits them
    assert np.allclose(emb, laplacian_eigenmaps(a, 2))  # deterministic, signs fixed


def test_work0016_spectral_step_appends_or_replaces_features(tmp_path):
    table = pl.DataFrame({"id": [f"r{i}" for i in range(12)], "feature_a": np.arange(12.0),
                          "y": np.arange(12.0)})
    seeds = {"graph_edges": (_two_cliques(), "parquet"), "feature_table": (table, "parquet")}
    result, store = _run(tmp_path / "keep", [SpectralEmbedStep()], seeds, {"spectral": {"components": 3}})
    out = _load(result, store, "spectral_table")
    assert out.columns == ["id", "feature_a", "y", "feature_spec0", "feature_spec1", "feature_spec2"]
    emb = _load(result, store, "spectral_embedding")
    assert emb.columns == ["id", "y", "e0", "e1", "e2"]
    assert _manifest(result, "spectral")["kinds"] == {"spectral_table": kinds.TABLE,
                                                      "spectral_embedding": kinds.EMBEDDING}
    result, store = _run(tmp_path / "drop", [SpectralEmbedStep()], seeds,
                         {"spectral": {"components": 2, "keep_features": False}})
    assert _load(result, store, "spectral_table").columns == ["id", "y", "feature_spec0", "feature_spec1"]
    with pytest.raises(ValueError, match="not this table's graph"):
        _run(tmp_path / "bad", [SpectralEmbedStep()],
             {"graph_edges": (_two_cliques(), "parquet"), "feature_table": (table.head(8), "parquet")})


# --------------------------------------------------------------------------- backends


@pytest.fixture(scope="module")
def backends():
    pytest.importorskip("torch")
    from mlpipe.backends.graph_backend import GraphChebBackend, GraphSageBackend

    return {"graph_sage": GraphSageBackend, "graph_cheb": GraphChebBackend}


@pytest.mark.parametrize("kind", ["graph_sage", "graph_cheb"])
@pytest.mark.parametrize("node_features", [True, False])
def test_work0016_labels_of_non_train_nodes_never_reach_the_fit(backends, kind, node_features):
    df = _nodes(60)
    feats = [c for c in df.columns if c.startswith("feature_")]
    edges, y = _edges(df), df["target"].to_numpy()
    train = np.arange(0, 60, 2)
    params = {**FAST, "node_features": node_features, "dropout": 0.2}

    def fit(labels, eval_idx=None):
        b = backends[kind]()
        b.fit_graph(df.select(feats), labels, edges, train, params, eval_idx=eval_idx)
        return b

    base = fit(y)
    scrambled = y.copy()
    scrambled[1::2] = np.random.default_rng(9).normal(scale=100.0, size=30)  # every non-train label
    assert np.array_equal(base.predict_graph(), fit(scrambled).predict_graph())
    # an eval set records a validation curve, and still does not steer the fit
    evald = fit(scrambled, eval_idx=np.arange(1, 60, 2))
    assert np.array_equal(base.predict_graph(), evald.predict_graph())
    assert set(evald.history()) == {"train_mse", "valid_mse"} and len(evald.history()["valid_mse"]) == 30
    assert set(base.history()) == {"train_mse"}
    # the train labels DO matter
    other = y.copy()
    other[train] = other[train][::-1]
    assert not np.array_equal(base.predict_graph(), fit(other).predict_graph())


def test_work0016_graph_backend_shapes_pickle_and_refusals(backends):
    df = _nodes(40)
    feats = [c for c in df.columns if c.startswith("feature_")]
    b = backends["graph_cheb"]()
    b.fit_graph(df.select(feats), df["target"].to_numpy(), _edges(df), np.arange(40),
                {**FAST, "K": 4})
    assert b.predict_graph().shape == (40,) and b.embed_graph().shape == (40, 8)
    again = pickle.loads(pickle.dumps(b))
    assert np.array_equal(again.predict_graph(), b.predict_graph())
    assert all(isinstance(v, np.ndarray) for v in again._weights.values())  # no tensors stored
    with pytest.raises(TypeError, match="GraphTrainStep"):
        b.fit(df.select(feats), df["target"].to_numpy(), {})
    with pytest.raises(TypeError, match="transductive"):
        b.predict(df.select(feats))
    with pytest.raises(MemoryError, match="budget"):
        b.fit_graph(df.select(feats), df["target"].to_numpy(), _edges(df), np.arange(40),
                    {**FAST, "vram_budget_gb": 1e-9})
    with pytest.raises(ValueError, match="unknown params"):
        b.fit_graph(df.select(feats), df["target"].to_numpy(), _edges(df), np.arange(40), {"hiden": 4})
    nan_y = df["target"].to_numpy().copy()
    nan_y[3] = np.nan
    with pytest.raises(ValueError, match="null/NaN on 1 train"):
        b.fit_graph(df.select(feats), nan_y, _edges(df), np.arange(40), FAST)
    b.fit_graph(df.select(feats), nan_y, _edges(df), np.arange(4, 40), FAST)  # unlabelled node: fine


def test_work0016_sage_aggregates_the_weighted_neighbour_mean(backends):
    """One layer, no hidden nonlinearity to undo: GraphSAGE's operator is the
    row-normalised weight matrix, so an isolated pair averages each other."""
    edges = pl.DataFrame({"source": [0, 1], "target": [1, 0], "weight": [0.5, 0.5]})
    op = backends["graph_sage"]()._operator(
        sp.csr_matrix((edges["weight"].to_numpy(), (edges["source"], edges["target"])), shape=(3, 3)), {})
    assert np.allclose(op.toarray(), [[0, 1, 0], [1, 0, 0], [0, 0, 0]])  # node 2 isolated: zeros


# --------------------------------------------------------------------------- GraphTrainStep


def test_work0016_graph_train_config_needs_fit_graph():
    with pytest.raises(ValueError, match="no `fit_graph`"):
        GraphTrainConfig.model_validate({"model": {"kind": "lightgbm"}})
    with pytest.raises(ValueError, match="unknown model kind"):
        GraphTrainConfig.model_validate({"model": {"kind": "nope"}})
    assert GraphTrainStep().code_deps({"model": {"kind": "graph_cheb"}}) == ["mlpipe.backends.graph_backend"]


def test_work0016_graph_train_oof_has_train_steps_shape(backends, tmp_path):
    df = _nodes(48).with_columns(pl.Series("grp", [f"g{i // 2}" for i in range(48)]))
    plan = build_group_plan(df["grp"], 48, GroupKFoldConfig(n_folds=3, group_column="grp"))
    seeds = {"feature_table": (df, "parquet"), "fold_plan": (plan, "joblib"),
             "graph_edges": (_edges(df), "parquet")}
    cfg = {"graph_train": {"model": {"kind": "graph_sage", "params": FAST}},
           "score": {"task": "regression"}}
    steps = [GraphTrainStep(), ScoreStep().bound(keys={"predictions": "oof_preds"})]
    result, store = _run(tmp_path / "g", steps, seeds, cfg)
    oof = _load(result, store, "oof_preds")
    tab, tstore = _run(tmp_path / "t", [TrainStep()], seeds, {
        "train": {"model": {"kind": "lightgbm", "params": {"n_estimators": 5, "min_child_samples": 5,
                                                         "n_jobs": 1}}}})
    reference = _load(tab, tstore, "oof_preds")
    assert oof.columns == reference.columns == ["grp", "prediction", "target"]
    assert oof.schema == reference.schema
    assert oof.drop("prediction").equals(reference.drop("prediction"))
    assert not oof["prediction"].is_nan().any()
    m = _manifest(result, "graph_train")
    assert m["meta"]["plan_hash"] == plan.plan_hash
    assert m["meta"]["split_rows_hash"] == plan.meta["split_rows_hash"]
    assert m["kinds"] == {"model": kinds.MODEL, "oof_preds": kinds.PREDICTIONS,
                          "train_history": kinds.CURVES, "node_embeddings": kinds.EMBEDDING}
    assert {"fold0_corr", "fold2_corr"} <= set(m["metrics"])
    emb = _load(result, store, "node_embeddings")
    assert emb.columns[:3] == ["node_id", "community", "target"] and emb.height == 48
    model = _load(result, store, "model")
    assert model["transductive"] and len(model["fold_models"]) == 3
    assert _manifest(result, "score")["meta"]["rows_hash"] is not None
    hist = _load(result, store, "train_history")
    assert set(hist["split"].unique().to_list()) == {"train", "valid"}


# --------------------------------------------------------------------------- demo-graph (G3, acceptance 2)


def _invoke(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


def _statuses(root) -> dict[str, str]:
    entries = ManifestLog(root / "manifests").entries()
    last = entries[-1]["run_id"]
    return {m["step"]: m["status"] for m in entries if m["run_id"] == last}


@pytest.fixture(scope="module")
def graph_run(tmp_path_factory):
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("demo_graph")
    dirs = ["--store-dir", root / "store", "--manifests-dir", root / "manifests"]
    first = _invoke("run", "--pipeline", "demo-graph", "--tag", "g", *dirs)
    assert first.exit_code == 0, first.output
    return root, _statuses(root)


def test_work0016_demo_graph_runs_then_caches(graph_run):
    root, first = graph_run
    assert list(first)[:3] == ["make", "graph", "cvplan"]
    assert {f"score_{a}" for a in demo_graph.ARMS} <= set(first)
    assert set(first.values()) == {"success"}
    second = _invoke("run", "--pipeline", "demo-graph", "--store-dir", root / "store",
                     "--manifests-dir", root / "manifests")
    assert second.exit_code == 0, second.output
    assert set(_statuses(root).values()) == {"cached"}


def test_work0016_demo_graph_six_arms_comparable_and_view(graph_run):
    root, _ = graph_run
    result = _invoke("compare", "--pipeline", "demo-graph", "--runs", "g", "--json",
                     "--manifests-dir", root / "manifests")
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert doc["mode"] == "arms" and doc["verdict"]["status"] == "comparable"
    assert {r["run_id"] for r in doc["runs"]} == {f"score_{a}" for a in demo_graph.ARMS}
    page = root / "view.html"
    view = _invoke("view", "--pipeline", "demo-graph", "--runs", "g", "--out", page,
                   "--store-dir", root / "store", "--manifests-dir", root / "manifests")
    assert view.exit_code == 0, view.output
    text = page.read_text()
    for heading in ("Degree distribution", "Embedding PCA", "Training curves", "Metrics"):
        assert heading in text, heading


def _fold_corrs(store, entries, key: str, plan) -> np.ndarray:
    h = next(m["outputs"][key] for m in entries if key in m["outputs"])
    oof = store.load(h)
    p, y = oof["prediction"].to_numpy(), oof["target"].to_numpy()
    return np.array([np.corrcoef(p[va], y[va])[0, 1] for _, va in plan.folds])


def _beats(store, entries, arm: str) -> tuple[float, float]:
    plan = store.load(next(m["outputs"]["fold_plan"] for m in entries if "fold_plan" in m["outputs"]))
    graph = _fold_corrs(store, entries, f"oof_preds_{arm}", plan)
    control = _fold_corrs(store, entries, "oof_preds_tabular", plan)
    spread = max(graph.std(), control.std())
    return graph.mean() - control.mean(), spread


def test_work0016_demo_graph_a_graph_arm_beats_the_control_by_more_than_fold_spread(graph_run):
    """Acceptance 2, on the default run: GraphSAGE's mean fold correlation exceeds
    the LightGBM control's by more than the larger of the two fold spreads (std)."""
    root, _ = graph_run
    store, entries = LocalCasStore(root / "store"), ManifestLog(root / "manifests").entries()
    margin, spread = _beats(store, entries, "sage")
    assert margin > spread > 0, (margin, spread)


@pytest.mark.parametrize("seed", [1, 2])
def test_work0016_demo_graph_margin_holds_on_other_seeds(tmp_path, seed):
    pytest.importorskip("torch")
    cfg = json.loads(json.dumps(demo_graph.DEFAULT_CONFIG))
    cfg["make"]["seed"] = seed
    cfg["pipeline"] = {"arms": ["tabular", "sage"]}
    cfg = {k: v for k, v in cfg.items() if not k.endswith(("_spectral", "_nofeat", "_cheb"))}
    store = LocalCasStore(tmp_path / "store")
    result = Pipeline(demo_graph.build_steps(cfg), store, tmp_path / "manifests", cfg).run()
    margin, spread = _beats(store, result["manifests"], "sage")
    assert margin > spread > 0, (margin, spread)


def test_work0016_demo_graph_pipeline_config():
    assert demo_graph.PIPELINE_CONFIG().arms == list(demo_graph.ARMS)
    names = [s.name for s in demo_graph.build_steps({"pipeline": {"arms": ["tabular", "cheb_nofeat"]}})]
    assert names == ["make", "graph", "cvplan", "train_tabular", "score_tabular",
                     "graph_train_cheb_nofeat", "score_cheb_nofeat"]
    with pytest.raises(ValueError, match="pipeline.arms"):
        demo_graph.build_steps({"pipeline": {"arms": ["tabular", "gat"]}})
