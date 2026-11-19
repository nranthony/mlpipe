"""work/0015 C13 — generic steps (score, blend, cluster, explain, embed), kind tags
on the existing steps, and the `demo-branches` pipeline end to end."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import yaml
from typer.testing import CliRunner

from mlpipe import kinds
from mlpipe.backends.lightgbm_backend import LightGBMBackend
from mlpipe.cli import app
from mlpipe.core.manifest import ManifestLog
from mlpipe.core.pipeline import Pipeline
from mlpipe.core.store import LocalCasStore
from mlpipe.steps import demo_branches
from mlpipe.steps.blend import BlendStep
from mlpipe.steps.cluster import ClusterStep
from mlpipe.steps.demo_tabular import customers
from mlpipe.steps.embed import EmbedStep
from mlpipe.steps.explain import ExplainStep
from mlpipe.steps.groupcv import GroupKFoldConfig, GroupKFoldStep, build_group_plan
from mlpipe.steps.identity import holdout_hash, scored_rows_hash
from mlpipe.steps.score import ScoreStep
from mlpipe.steps.tabular_eval import TabularEvalStep
from mlpipe.steps.tabular_metrics import regression_metrics
from mlpipe.steps.train import HISTORY_SCHEMA, IMPORTANCE_SCHEMA, TrainStep

# --------------------------------------------------------------------------- helpers


def _run(tmp_path, steps, seeds: dict, config: dict | None = None):
    """Run `steps` with `seeds` ({key: (obj, ext)}) put in the store first."""
    store = LocalCasStore(tmp_path / "store")
    seeded = [store.save(obj, key, ext=ext) for key, (obj, ext) in seeds.items()]
    pipe = Pipeline(steps, store, tmp_path / "manifests", config or {})
    result = pipe.run(seeds=seeded)
    return result, store


def _load(result, store, key):
    return store.load(result["artifacts"][key].content_hash)


def _manifest(result, step):
    return next(m for m in result["manifests"] if m["step"] == step)


def _plan(n_rows: int, n_folds: int = 2):
    return build_group_plan(None, n_rows, GroupKFoldConfig(n_folds=n_folds))


def _preds(pred, target, ids=None) -> pl.DataFrame:
    ids = ids if ids is not None else [f"r{i}" for i in range(len(pred))]
    return pl.DataFrame({"row": ids, "prediction": np.asarray(pred, dtype=np.float64),
                         "y": np.asarray(target, dtype=np.float64)})


def _tables(seed: int = 0):
    rng = np.random.default_rng(seed)
    return customers(30, 0, rng), customers(10, 1000, rng)


def _lightgbm(train: pl.DataFrame):
    feats = [c for c in train.columns if c.startswith("feature_")]
    backend = LightGBMBackend()
    backend.fit(train.select(feats), train["spend"].to_numpy(),
                {"n_estimators": 10, "num_leaves": 4, "min_child_samples": 5, "n_jobs": 1})
    return {"full": backend}


class NoCapabilities:
    """A backend with only the ModelBackend port."""

    def predict(self, X):
        return np.zeros(X.height)


# --------------------------------------------------------------------------- score


def test_work0015_score_reports_metrics_and_plan_identity(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    pred = y + rng.normal(scale=0.5, size=40)
    pred[[3, 7]] = np.nan  # rows no fold validated
    plan = _plan(40)
    result, store = _run(tmp_path, [ScoreStep()],
                         {"predictions": (_preds(pred, y), "parquet"), "fold_plan": (plan, "joblib")})
    report = _load(result, store, "score_report")
    keep = ~np.isnan(pred)
    assert report["metrics"] == pytest.approx(regression_metrics(y[keep], pred[keep]))
    assert report["metrics"]["n_rows"] == 38
    assert (report["plan_hash"], report["rows_hash"]) == (plan.plan_hash,
                                                          scored_rows_hash(plan, _preds(pred, y)))
    assert (report["task"], report["target"]) == ("regression", "y")  # target: after `prediction`
    m = _manifest(result, "score")
    assert m["kinds"] == {"score_report": kinds.METRICS}
    assert m["meta"]["plan_hash"] == plan.plan_hash
    assert m["metrics"]["rmse"] == pytest.approx(report["metrics"]["rmse"])


def test_work0015_score_needs_a_target_and_a_plan_that_fits(tmp_path):
    no_target = pl.DataFrame({"row": ["a", "b", "c", "d"], "prediction": [0.1, 0.2, 0.3, 0.4]})
    with pytest.raises(ValueError, match="no target column"):
        _run(tmp_path / "a", [ScoreStep()],
             {"predictions": (no_target, "parquet"), "fold_plan": (_plan(4), "joblib")})
    with pytest.raises(ValueError, match="not this table's plan"):
        _run(tmp_path / "b", [ScoreStep()],
             {"predictions": (_preds([0.1] * 4, [0.0] * 4), "parquet"),
              "fold_plan": (_plan(10), "joblib")})
    # every index fits, but the plan was built over fewer rows: still not its plan
    with pytest.raises(ValueError, match="built over 4 rows .* has 6"):
        _run(tmp_path / "c", [ScoreStep()],
             {"predictions": (_preds([0.1] * 6, [0.0] * 6), "parquet"),
              "fold_plan": (_plan(4), "joblib")})


def test_work0015_rows_hash_covers_the_scored_values_not_the_predictions():
    plan = _plan(4)
    base = _preds([0.1, 0.2, 0.3, 0.4], [1.0, 2.0, 3.0, 4.0])
    h = scored_rows_hash(plan, base)
    assert scored_rows_hash(plan, base.with_columns(pl.col("prediction") * 2)) == h
    assert scored_rows_hash(plan, base.with_columns(pl.col("y").cast(pl.Float32))) == h
    assert scored_rows_hash(plan, base.with_columns(pl.col("y").reverse())) != h  # other rows
    assert scored_rows_hash(plan, base.with_columns(pl.lit("x").alias("row"))) != h
    keyed = build_group_plan(None, 4, GroupKFoldConfig(n_folds=2, id_column="i"),
                             pl.Series("i", ["a", "b", "c", "d"]))
    assert scored_rows_hash(keyed, base) != h  # the split's own identity is in it too


def test_work0015_holdout_hash_covers_target_and_group():
    a = pl.DataFrame({"g": ["x", "x", "y"], "t": [1.0, 2.0, 3.0], "feature_q": [0.0, 0.0, 0.0]})
    h = holdout_hash(a, "t", "g")
    assert holdout_hash(a.with_columns(pl.col("feature_q") + 1), "t", "g") == h
    assert holdout_hash(a.with_columns(pl.col("t").reverse()), "t", "g") != h
    assert holdout_hash(a.with_columns(pl.lit("z").alias("g")), "t", "g") != h
    assert holdout_hash(a, "t", "g") != holdout_hash(a, "t") == holdout_hash(a, "t", "absent")


def test_work0015_score_binary_with_a_configured_target(tmp_path):
    df = pl.DataFrame({"prediction": [0.9, 0.2, 0.7, 0.4], "label": [1.0, 0.0, 1.0, 0.0],
                       "other": [0.0, 0.0, 0.0, 0.0]})
    result, store = _run(tmp_path, [ScoreStep()],
                         {"predictions": (df, "parquet"), "fold_plan": (_plan(4), "joblib")},
                         {"score": {"task": "binary", "target": "label"}})
    report = _load(result, store, "score_report")
    assert report["metrics"]["roc_auc"] == 1.0 and report["target"] == "label"


# --------------------------------------------------------------------------- blend


def _blend(tmp_path, frames, weights=None):
    sources = [f"p{i}" for i in range(len(frames))]
    return _run(tmp_path, [BlendStep(sources=sources)],
                {s: (f, "parquet") for s, f in zip(sources, frames, strict=True)},
                {"blend": {"weights": weights}})


def test_work0015_blend_means_with_and_without_weights(tmp_path):
    y = [1.0, np.nan, 3.0, 4.0]  # an unresolved target: NaN == NaN across sources
    a, b = _preds([1.0, 2.0, np.nan, 4.0], y), _preds([3.0, 4.0, 5.0, 8.0], y)
    result, store = _blend(tmp_path / "eq", [a, b])
    out = _load(result, store, "blend_preds")
    assert out.columns == ["row", "prediction", "y"]
    np.testing.assert_allclose(out["prediction"].to_numpy(), [2.0, 3.0, np.nan, 6.0])
    assert out["row"].equals(a["row"]) and out["y"].equals(a["y"])
    assert _manifest(result, "blend")["kinds"] == {"blend_preds": kinds.PREDICTIONS}

    result, store = _blend(tmp_path / "w", [a, b], weights=[3.0, 1.0])
    np.testing.assert_allclose(_load(result, store, "blend_preds")["prediction"].to_numpy(),
                               [1.5, 2.5, np.nan, 5.0])


def test_work0015_blend_zero_weight_source_takes_no_part(tmp_path):
    y = [1.0, 2.0, 3.0]
    a, b = _preds([1.0, 2.0, 3.0], y), _preds([np.nan, 5.0, np.nan], y)
    result, store = _blend(tmp_path, [a, b], weights=[1.0, 0.0])
    np.testing.assert_allclose(_load(result, store, "blend_preds")["prediction"].to_numpy(),
                               [1.0, 2.0, 3.0])


def test_work0015_blend_refusals(tmp_path):
    a = _preds([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="rows"):
        _blend(tmp_path / "rows", [a, _preds([1.0, 2.0], [1.0, 2.0])])
    with pytest.raises(ValueError, match="target column differs"):
        _blend(tmp_path / "target", [a, _preds([1.0, 2.0, 3.0], [1.0, 2.0, 9.0])])
    with pytest.raises(ValueError, match="'row' differs"):
        _blend(tmp_path / "ids", [a, _preds([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], ids=["x", "y", "z"])])
    with pytest.raises(ValueError, match="3 weights for 2 sources"):
        _blend(tmp_path / "count", [a, a], weights=[1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="non-negative"):
        _blend(tmp_path / "neg", [a, a], weights=[1.0, -1.0])
    with pytest.raises(ValueError, match="two or more"):
        BlendStep(sources=["only"])


def test_work0015_blend_sources_are_in_the_signature(tmp_path):
    a = _preds([1.0, 2.0], [1.0, 2.0])
    seeds = {k: (a, "parquet") for k in ("p0", "p1", "p2")}
    first, _ = _run(tmp_path, [BlendStep(sources=["p0", "p1"])], seeds)
    second, _ = _run(tmp_path, [BlendStep(sources=["p0", "p2"])], seeds)
    assert _manifest(first, "blend")["signature"] != _manifest(second, "blend")["signature"]


# --------------------------------------------------------------------------- cluster


def _cluster(tmp_path, train, validation, cfg=None):
    return _run(tmp_path, [ClusterStep()],
                {"feature_table": (train, "parquet"), "feature_validation": (validation, "parquet")},
                {"cluster": {"k": 3, "id_columns": ["customer_id"], **(cfg or {})}})


def test_work0015_cluster_fits_on_train_only_and_is_deterministic(tmp_path):
    train, validation = _tables()
    result, store = _cluster(tmp_path / "a", train, validation)
    clustered = _load(result, store, "clustered_table")
    assert clustered.columns == [*train.columns, "feature_cluster"]
    assert clustered["feature_cluster"].dtype == pl.Int32
    assert clustered.drop("feature_cluster").equals(train)
    assignments = _load(result, store, "cluster_assignments")
    assert assignments.columns == ["customer_id", "cluster"]
    assert assignments["cluster"].equals(clustered["feature_cluster"], check_names=False)
    model = _load(result, store, "fitted_clusterer")
    feats = [c for c in validation.columns if c.startswith("feature_")]
    valid = _load(result, store, "clustered_validation")
    np.testing.assert_array_equal(valid["feature_cluster"].to_numpy(),
                                  model.predict(validation.select(feats).to_numpy()))
    m = _manifest(result, "cluster")
    assert m["kinds"]["cluster_assignments"] == kinds.ASSIGNMENTS
    assert m["kinds"]["fitted_clusterer"] == kinds.MODEL

    # other validation rows: the train side (centroids, labels) does not move
    other = validation.with_columns(pl.col("feature_x1") * 100)
    again, store2 = _cluster(tmp_path / "b", train, other)
    assert (again["artifacts"]["clustered_table"].content_hash
            == result["artifacts"]["clustered_table"].content_hash)
    np.testing.assert_array_equal(_load(again, store2, "fitted_clusterer")[-1].cluster_centers_,
                                  model[-1].cluster_centers_)
    # a fresh store and log, same seed: the same bytes
    rerun, _ = _cluster(tmp_path / "c", train, validation)
    for key in ("clustered_table", "clustered_validation", "cluster_assignments"):
        assert rerun["artifacts"][key].content_hash == result["artifacts"][key].content_hash


def test_work0015_cluster_without_scaling_and_refusals(tmp_path):
    train, validation = _tables()
    result, store = _cluster(tmp_path / "raw", train, validation, {"scale": False})
    assert type(_load(result, store, "fitted_clusterer")).__name__ == "KMeans"
    holed = train.with_columns(pl.when(pl.int_range(pl.len()) == 2).then(None)
                               .otherwise(pl.col("feature_x2")).alias("feature_x2"))
    with pytest.raises(ValueError, match=r"nulls/NaN in \['feature_x2'\]"):
        _cluster(tmp_path / "null", holed, validation)
    with pytest.raises(ValueError, match="id_columns"):
        _cluster(tmp_path / "ids", train, validation, {"id_columns": ["nope"]})
    with pytest.raises(ValueError, match="greater than or equal to 2"):
        _cluster(tmp_path / "k", train, validation, {"k": 1})


# --------------------------------------------------------------------------- explain / embed


def test_work0015_explain_is_the_mean_of_the_backend_contributions(tmp_path):
    train, validation = _tables()
    model = _lightgbm(train)
    result, store = _run(tmp_path, [ExplainStep()],
                         {"model": (model, "joblib"), "feature_validation": (validation, "parquet")})
    out = _load(result, store, "attributions")
    feats = [c for c in validation.columns if c.startswith("feature_")]
    contrib = model["full"].contributions(validation.select(feats))
    assert out["feature"].to_list() == feats  # the bias column is not a feature
    np.testing.assert_allclose(out["mean"].to_numpy(), contrib[:, :-1].mean(axis=0))
    np.testing.assert_allclose(out["mean_abs"].to_numpy(), np.abs(contrib[:, :-1]).mean(axis=0))
    assert _manifest(result, "explain")["kinds"] == {"attributions": kinds.ATTRIBUTION}


def test_work0015_explain_samples_deterministically_and_needs_the_capability(tmp_path):
    train, validation = _tables()
    seeds = {"model": (_lightgbm(train), "joblib"), "feature_validation": (validation, "parquet")}
    cfg = {"explain": {"max_rows": 15, "seed": 3}}
    a, _ = _run(tmp_path / "a", [ExplainStep()], seeds, cfg)
    b, _ = _run(tmp_path / "b", [ExplainStep()], seeds, cfg)
    assert a["artifacts"]["attributions"].content_hash == b["artifacts"]["attributions"].content_hash
    assert _manifest(a, "explain")["meta"]["explain"]["rows"] == 15
    with pytest.raises(TypeError, match=r"NoCapabilities .*no `contributions\(X\)`"):
        _run(tmp_path / "c", [ExplainStep()],
             {"model": ({"full": NoCapabilities()}, "joblib"),
              "feature_validation": (validation, "parquet")})


def test_work0015_embed_shape_from_the_torch_backend(tmp_path):
    pytest.importorskip("torch")
    from mlpipe.backends.torch_backend import TorchMLPBackend

    train, validation = _tables()
    feats = [c for c in train.columns if c.startswith("feature_")]
    backend = TorchMLPBackend()
    backend.fit(train.select(feats).cast(pl.Float32), train["spend"].to_numpy(),
                {"hidden": [16, 5], "epochs": 1, "batch_size": 32})
    result, store = _run(tmp_path, [EmbedStep()],
                         {"model": ({"full": backend}, "joblib"),
                          "feature_validation": (validation, "parquet")},
                         {"embed": {"max_rows": 25}})
    out = _load(result, store, "embeddings")
    assert out.columns == ["customer_id", "spend", "churned", "e0", "e1", "e2", "e3", "e4"]
    assert out.height == 25
    assert all(out[f"e{i}"].dtype == pl.Float32 for i in range(5))
    assert _manifest(result, "embed")["kinds"] == {"embeddings": kinds.EMBEDDING}


def test_work0015_embed_needs_the_capability(tmp_path):
    train, validation = _tables()
    with pytest.raises(TypeError, match=r"LightGBMBackend .*no `embed\(X\)`"):
        _run(tmp_path, [EmbedStep()],
             {"model": (_lightgbm(train), "joblib"), "feature_validation": (validation, "parquet")})


# --------------------------------------------------------------------------- kinds on existing steps


def _invoke(root, *args):
    return CliRunner().invoke(app, [*args, "--store-dir", str(root / "store"),
                                    "--manifests-dir", str(root / "manifests")])


def _statuses(root) -> dict[str, str]:
    """Statuses of the latest run in the manifest log."""
    entries = ManifestLog(root / "manifests").entries()
    last = entries[-1]["run_id"]
    return {m["step"]: m["status"] for m in entries if m["run_id"] == last}


def test_work0015_demo_tabular_manifests_carry_kinds(tmp_path):
    small = ["--set", "make.customers=30", "--set", "make.validation_customers=10",
             "--set", "train.model.params.n_estimators=5"]
    result = _invoke(tmp_path, "run", "--pipeline", "demo-tabular", *small)
    assert result.exit_code == 0, result.output
    by_step = {m["step"]: m["kinds"] for m in ManifestLog(tmp_path / "manifests").entries()}
    assert by_step["features"] == {"fitted_transformer": kinds.MODEL}
    assert by_step["cvplan"] == {"fold_plan": kinds.SPLIT}
    assert by_step["train"] == {"model": kinds.MODEL, "oof_preds": kinds.PREDICTIONS,
                                "train_history": kinds.CURVES,
                                "feature_importance": kinds.IMPORTANCE}
    assert by_step["evaluate"] == {"eval_report": kinds.METRICS, "eval_chart": kinds.REPORT}
    assert by_step["register"] == {"model_bundle": kinds.REPORT}


# --------------------------------------------------------------------------- demo-branches


@pytest.fixture(scope="module")
def branches_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("branches")
    first = _invoke(root, "run", "--pipeline", "demo-branches")
    assert first.exit_code == 0, first.output
    return root, _statuses(root)


def test_work0015_demo_branches_runs_then_caches(branches_run):
    root, first = branches_run
    assert list(first) == ["make", "features", "cvplan", "train_plain", "score_plain",
                           "cluster_clustered", "train_clustered", "score_clustered",
                           "explain_clustered", "blend", "score_blend"]
    assert set(first.values()) == {"success"}
    second = _invoke(root, "run", "--pipeline", "demo-branches")
    assert second.exit_code == 0, second.output
    assert set(_statuses(root).values()) == {"cached"}


def test_work0015_demo_branches_scores_share_one_split(branches_run):
    root, _ = branches_run
    store = LocalCasStore(root / "store")
    entries = ManifestLog(root / "manifests").entries()
    reports = {}
    for m in entries:
        for key, h in m["outputs"].items():
            if key.startswith("score_report_"):
                reports[key] = store.load(h)
    assert set(reports) == {"score_report_plain", "score_report_clustered", "score_report_blend"}
    assert len({(r["plan_hash"], r["rows_hash"]) for r in reports.values()}) == 1
    assert next(iter(reports.values()))["rows_hash"] is not None


def test_work0015_demo_branches_one_branch_change_reruns_only_it_and_the_blend(branches_run):
    root, _ = branches_run
    result = _invoke(root, "run", "--pipeline", "demo-branches",
                     "--set", "train_plain.model.params.num_leaves=4")
    assert result.exit_code == 0, result.output
    reran = {s for s, status in _statuses(root).items() if status == "success"}
    assert reran == {"train_plain", "score_plain", "blend", "score_blend"}
    kinds_of = {k: v for m in ManifestLog(root / "manifests").entries()
                for k, v in m.get("kinds", {}).items()}
    assert kinds_of["cluster_assignments_clustered"] == kinds.ASSIGNMENTS
    assert kinds_of["attributions_clustered"] == kinds.ATTRIBUTION
    assert kinds_of["blend_preds"] == kinds.PREDICTIONS


def test_work0015_demo_branches_one_branch_has_no_blend(tmp_path):
    cfg = {"pipeline": {"branches": ["plain"]}}
    assert [s.name for s in demo_branches.build_steps(cfg)] == [
        "make", "features", "cvplan", "train_plain", "score_plain"]
    with pytest.raises(ValueError, match="pipeline.branches"):
        demo_branches.build_steps({"pipeline": {"branches": ["plain", "nope"]}})
    # Every top-level key must name a built step, so a one-branch run drops the
    # other branch's subtrees from its config (see the demo module's docstring).
    keep = {k: v for k, v in demo_branches.DEFAULT_CONFIG.items()
            if not k.endswith(("_clustered", "_blend")) and k != "blend"}
    path = tmp_path / "plain.yaml"
    path.write_text(yaml.safe_dump(keep))
    result = _invoke(tmp_path, "run", "--pipeline", "demo-branches", "--config", str(path),
                     "--set", 'pipeline.branches=["plain"]')
    assert result.exit_code == 0, result.output
    assert list(_statuses(tmp_path)) == ["make", "features", "cvplan", "train_plain", "score_plain"]


# --------------------------------------------------------------------------- rows_hash / holdout_hash


def _plain_branch(tmp_path, **sets):
    """demo-branches' plain branch only, small: {step: manifest} of one run."""
    cfg = {k: v for k, v in demo_branches.DEFAULT_CONFIG.items()
           if not k.endswith(("_clustered", "_blend")) and k != "blend"}
    cfg = yaml.safe_load(yaml.safe_dump(cfg)) | {"pipeline": {"branches": ["plain"]}}
    for path, value in sets.items():
        step, key = path.split("__")
        cfg[step][key] = value
    store = LocalCasStore(tmp_path / "store")
    result = Pipeline(demo_branches.build_steps(cfg), store, tmp_path / "manifests", cfg).run()
    return {m["step"]: m for m in result["manifests"]}


def test_work0015_regenerated_rows_under_the_same_ids_change_rows_hash(tmp_path):
    """The review's reproduction: another make.seed regenerates every value but
    keeps the customer ids, so plan_hash and the split's key sequence match."""
    a = _plain_branch(tmp_path / "a", make__seed=0)
    b = _plain_branch(tmp_path / "b", make__seed=1)
    assert a["cvplan"]["meta"]["plan_hash"] == b["cvplan"]["meta"]["plan_hash"]
    assert a["cvplan"]["meta"]["split_rows_hash"] == b["cvplan"]["meta"]["split_rows_hash"]
    assert a["score_plain"]["meta"]["rows_hash"] != b["score_plain"]["meta"]["rows_hash"]


def test_work0015_a_hyperparameter_keeps_rows_hash(tmp_path):
    a = _plain_branch(tmp_path)
    tree = dict(demo_branches.DEFAULT_CONFIG["train_plain"]["model"])
    tree["params"] = {**tree["params"], "num_leaves": 4}
    b = _plain_branch(tmp_path, train_plain__model=tree)
    assert b["train_plain"]["status"] == "success"  # it really re-ran
    assert a["score_plain"]["meta"]["rows_hash"] == b["score_plain"]["meta"]["rows_hash"]


def test_work0015_a_feature_column_keeps_rows_hash(tmp_path):
    train, _ = _tables()
    cfg = {"cvplan": {"n_folds": 3, "group_column": "customer_id"},
           "train": {"model": {"kind": "lightgbm", "params": {"n_estimators": 5, "n_jobs": 1}},
                     "target": "spend"}}
    steps = [GroupKFoldStep(), TrainStep(), ScoreStep().bound(keys={"predictions": "oof_preds"})]
    hashes = []
    for name, table in (("plain", train), ("wider", train.with_columns(feature_extra=pl.lit(1.0)))):
        result, _ = _run(tmp_path / name, steps, {"feature_table": (table, "parquet")}, cfg)
        hashes.append(_manifest(result, "score")["meta"]["rows_hash"])
    assert hashes[0] == hashes[1] is not None


def test_work0015_other_holdout_rows_change_holdout_hash(tmp_path):
    train, validation = _tables()
    model = _lightgbm(train)
    plan = build_group_plan(train["customer_id"], train.height,
                            GroupKFoldConfig(n_folds=2, group_column="customer_id"))
    oof = train.select("customer_id", pl.col("spend").alias("prediction"), "spend")
    seen = []
    for name, holdout in (("a", validation), ("b", validation.reverse())):
        result, store = _run(tmp_path / name, [TabularEvalStep()], {
            "model": (model, "joblib"), "oof_preds": (oof, "parquet"),
            "fold_plan": (plan, "joblib"), "feature_validation": (holdout, "parquet"),
            "train_history": (pl.DataFrame(schema=HISTORY_SCHEMA), "parquet"),
            "feature_importance": (pl.DataFrame(schema=IMPORTANCE_SCHEMA), "parquet"),
        }, {"evaluate": {"target": "spend"}})
        report = _load(result, store, "eval_report")
        assert _manifest(result, "evaluate")["meta"]["holdout_hash"] == report["holdout_hash"]
        seen.append((report["rows_hash"], report["holdout_hash"]))
    assert seen[0][0] == seen[1][0] and seen[0][1] != seen[1][1]


def test_work0015_demo_branches_pipeline_config():
    model = demo_branches.PIPELINE_CONFIG
    assert model().model_dump() == demo_branches.DEFAULT_CONFIG["pipeline"]
    assert model().branches == list(demo_branches.BRANCHES)
    with pytest.raises(ValueError, match="extra"):
        model.model_validate({"branchs": ["plain"]})
    with pytest.raises(ValueError):
        demo_branches.build_steps({"pipeline": {"branchs": ["plain"]}})
