"""work/0015 modelling fixes — C10 (split identity, ADR-0013), C11 (train and
predict guards), C12 (backends, metric direction). Toy data only; every run's data
lives under tmp_path."""

from __future__ import annotations

import copy
import hashlib
import sys

import numpy as np
import polars as pl
import pytest
from sklearn.preprocessing import FunctionTransformer
from test_work0013_titanic_and_views import titanic_like

from mlpipe.backends import registry
from mlpipe.backends.lightgbm_backend import (
    EARLY_STOPPING,
    LightGBMBackend,
    LightGBMBinaryBackend,
)
from mlpipe.backends.torch_backend import TorchMLPBackend
from mlpipe.core.interfaces import FoldPlan
from mlpipe.core.pipeline import Pipeline
from mlpipe.core.signature import module_code_hash
from mlpipe.core.store import LocalCasStore
from mlpipe.examples.numerai.evaluate import EvaluateStep
from mlpipe.examples.titanic.pipeline import DEFAULT_CONFIG as TITANIC_CONFIG
from mlpipe.examples.titanic.pipeline import build_steps as titanic_steps
from mlpipe.steps import identity
from mlpipe.steps.charts import higher_is_better
from mlpipe.steps.cvplan import CVConfig, CVPlanStep, build_plan, check_folds
from mlpipe.steps.groupcv import GroupKFoldConfig, GroupKFoldStep, build_group_plan
from mlpipe.steps.identity import sequence_hash
from mlpipe.steps.ingest_file import sha256_file
from mlpipe.steps.predict import PredictStep
from mlpipe.steps.tabular_eval import TabularEvalStep
from mlpipe.steps.train import HISTORY_SCHEMA, IMPORTANCE_SCHEMA, TrainStep

# ------------------------------------------------------------------ C10 rows_hash


def test_work0015_sequence_hash_is_a_stable_length_prefixed_encoding():
    def sha(b):
        return hashlib.sha256(b)

    lengths = np.array([1, 1, 1], dtype="<i8").tobytes()
    expected = sha(sha(lengths).digest() + sha(b"123").digest()).hexdigest()  # any process
    assert sequence_hash(pl.Series([1, 2, 3], dtype=pl.Int64)) == expected
    assert sequence_hash(pl.Series([1, 2, 3], dtype=pl.Int32)) == expected  # dtype-free
    assert sequence_hash(pl.Series([1, 3, 2])) != expected  # row order counts
    assert sequence_hash(pl.Series(["12", "3"])) != sequence_hash(pl.Series(["1", "23"]))
    # null and NaN: deterministic, and neither collides with an empty or a "NaN" string
    with_null = pl.Series([1.0, None, float("nan")])
    assert sequence_hash(with_null) == sequence_hash(with_null.clone())
    assert sequence_hash(pl.Series(["a", None])) != sequence_hash(pl.Series(["a", ""]))
    assert sequence_hash(pl.Series([float("nan")])) == sequence_hash(pl.Series(["NaN"]))
    assert sequence_hash(pl.Series([], dtype=pl.Utf8)) == sha(
        sha(b"").digest() + sha(b"").digest()).hexdigest()


def test_work0015_sequence_hash_does_not_depend_on_slicing(monkeypatch):
    values = pl.Series([f"r{i}" for i in range(1000)]).set(pl.Series([False] * 999 + [True]), None)
    whole = sequence_hash(values)
    monkeypatch.setattr(identity, "CHUNK", 7)
    assert sequence_hash(values) == whole


def test_work0015_group_kfold_row_dropped_inside_a_group():
    groups = pl.Series("g", [f"c{i // 3}" for i in range(30)])
    cfg = GroupKFoldConfig(n_folds=5, group_column="g")
    full = build_group_plan(groups, groups.len(), cfg)
    dropped = groups.filter(pl.arange(0, 30, eager=True) != 4)  # c1 keeps two rows
    less = build_group_plan(dropped, dropped.len(), cfg)
    assert less.plan_hash == full.plan_hash  # same groups, same config
    assert less.meta["split_rows_hash"] != full.meta["split_rows_hash"]


def test_work0015_split_rows_hash_none_without_id_or_group_and_id_takes_precedence():
    cfg = GroupKFoldConfig(n_folds=5)
    assert build_group_plan(None, 50, cfg).meta["split_rows_hash"] is None
    ids = pl.Series("id", range(50))
    with_ids = build_group_plan(None, 50, GroupKFoldConfig(n_folds=5, id_column="id"), ids)
    assert with_ids.meta["split_rows_hash"] == sequence_hash(ids)
    assert with_ids.plan_hash == build_group_plan(None, 50, cfg).plan_hash  # id_column not in it

    eras = pl.Series("era", [f"e{i // 5:02d}" for i in range(50)])
    by_era = build_plan(eras, CVConfig(n_folds=2, purge_eras=0, embargo_eras=0))
    by_id = build_plan(eras, CVConfig(n_folds=2, purge_eras=0, embargo_eras=0, id_column="id"), ids)
    assert by_era.meta["split_rows_hash"] == sequence_hash(eras)
    assert by_id.meta["split_rows_hash"] == sequence_hash(ids)
    assert by_id.plan_hash == by_era.plan_hash
    assert by_era.meta["n_rows"] == with_ids.meta["n_rows"] == 50


def test_work0015_split_rows_hash_ignores_feature_columns(tmp_path):
    store = LocalCasStore(tmp_path / "store")
    config = {"cvplan": {"n_folds": 3, "group_column": "g"}}
    rows_hashes = []
    for seed in (0, 1):
        df = pl.DataFrame({"g": [f"c{i // 2}" for i in range(20)],
                           "feature_x": np.random.default_rng(seed).normal(size=20)})
        seeds = [store.save(df, "feature_table", ext="parquet")]
        (m,) = Pipeline([GroupKFoldStep()], store, tmp_path / f"m{seed}", config).run(
            seeds=seeds)["manifests"]
        assert "rows_hash" not in m["meta"]  # a split vouches for no scored rows
        rows_hashes.append(m["meta"]["split_rows_hash"])
    assert rows_hashes[0] == rows_hashes[1] is not None


@pytest.fixture()
def titanic_cfg(tmp_path):
    src = tmp_path / "raw" / "titanic" / "train.csv"
    src.parent.mkdir(parents=True)
    titanic_like(300).write_csv(src)
    cfg = copy.deepcopy(TITANIC_CONFIG)
    cfg["download_dir"] = str(tmp_path / "raw")
    cfg["tracker"] = {"kind": "none"}
    cfg["ingest"]["files"]["raw_train"]["sha256"] = sha256_file(src)
    cfg.pop("ingest_test")
    cfg["train"]["model"]["params"]["n_estimators"] = 20
    return cfg


def test_work0015_titanic_clean_seed_moves_rows_hash_not_plan_hash(titanic_cfg, tmp_path):
    """The audit's reproduction: another clean.seed is another train set and holdout
    of the same size, so plan_hash cannot tell them apart; rows_hash does."""
    store = LocalCasStore(tmp_path / "store")
    runs = {}
    for seed in (0, 1):
        cfg = copy.deepcopy(titanic_cfg)
        cfg["clean"]["seed"] = seed
        result = Pipeline(titanic_steps(), store, tmp_path / "m", cfg).run()
        by_step = {m["step"]: m for m in result["manifests"]}
        report = store.load(result["artifacts"]["eval_report"].content_hash)
        bundle = store.load(result["artifacts"]["model_bundle"].content_hash)
        split = by_step["cvplan"]["meta"]["split_rows_hash"]
        assert split is not None and by_step["train"]["meta"]["split_rows_hash"] == split
        rh, hh = report["rows_hash"], report["holdout_hash"]
        assert None not in (rh, hh) and rh != split
        assert (bundle["rows_hash"], bundle["holdout_hash"]) == (rh, hh)
        for step in ("evaluate", "register"):
            assert by_step[step]["meta"]["rows_hash"] == rh
            assert by_step[step]["meta"]["holdout_hash"] == hh
        runs[seed] = (by_step["cvplan"]["meta"]["plan_hash"], split, rh, hh)
    assert runs[0][0] == runs[1][0]  # same plan hash ...
    assert all(runs[0][i] != runs[1][i] for i in (1, 2, 3))  # ... different rows


def test_work0015_titanic_id_column_survives_into_feature_table(titanic_cfg, tmp_path):
    store = LocalCasStore(tmp_path / "store")
    result = Pipeline(titanic_steps(), store, tmp_path / "m", titanic_cfg).run(to_step="features")
    assert "PassengerId" in store.load(result["artifacts"]["feature_table"].content_hash).columns


def test_work0015_empty_fold_raises_at_plan_time(tmp_path):
    eras = pl.Series("era", [f"e{i // 4:02d}" for i in range(120)])  # 30 eras
    cfg = CVConfig(n_folds=4, purge_eras=12, embargo_eras=4)
    with pytest.raises(ValueError, match=r"fold 1 of 4 has an empty train side "
                                         r"\(purge_eras=12, embargo_eras=4\)"):
        check_folds(build_plan(eras, cfg), cfg)

    store = LocalCasStore(tmp_path / "store")
    df = pl.DataFrame({"era": eras, "feature_x": np.zeros(120)})
    with pytest.raises(ValueError, match="purge_eras=12"):
        Pipeline([CVPlanStep()], store, tmp_path / "m", {"cvplan": cfg.model_dump()}).run(
            seeds=[store.save(df, "feature_table", ext="parquet")])
    check_folds(build_plan(eras, CVConfig(n_folds=4, purge_eras=2, embargo_eras=1)), cfg)


# ------------------------------------------------------------------ C11 guards

HOST = "host15"
HOST_FILES = {
    # the entry-point module re-exports a class defined in a submodule
    "__init__.py": "from host15.impl import Slope\n\n__all__ = ['Slope']\n",
    "impl.py": '''\
import numpy as np


class Slope:
    """y = w * feature_a. A NaN feature gives a NaN prediction, as a backend
    that cannot handle missing values would."""

    def fit(self, X, y, params):
        x = X["feature_a"].to_numpy()
        keep = ~np.isnan(x)
        self.w = float(np.dot(x[keep], y[keep]) / np.dot(x[keep], x[keep]))

    def predict(self, X):
        return X["feature_a"].to_numpy() * self.w
''',
}


@pytest.fixture()
def host(tmp_path, monkeypatch):
    pkg = tmp_path / "site" / HOST
    pkg.mkdir(parents=True)
    for name, text in HOST_FILES.items():
        (pkg / name).write_text(text)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    monkeypatch.setitem(registry.REGISTRY, "slope15", f"{HOST}:Slope")
    yield
    for name in [m for m in sys.modules if m == HOST or m.startswith(f"{HOST}.")]:
        del sys.modules[name]


def table(n: int, nan_rows=(), seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    a[list(nan_rows)] = np.nan
    return pl.DataFrame({
        "row_id": [f"r{seed}_{i}" for i in range(n)],
        "feature_a": a,
        "target": np.nan_to_num(a) * 2.0 + rng.normal(scale=0.1, size=n),
    })


def train_run(tmp_path, df, plan, store=None):
    store = store or LocalCasStore(tmp_path / "store")
    seeds = [store.save(df, "feature_table", ext="parquet"), store.save(plan, "fold_plan", ext="joblib")]
    config = {"train": {"model": {"kind": "slope15"}}}
    return store, Pipeline([TrainStep()], store, tmp_path / "m", config).run(seeds=seeds)


def test_work0015_backend_nan_raises_in_train_with_row_count(host, tmp_path):
    df = table(40, nan_rows=[1, 5, 9])
    plan = build_group_plan(None, 40, GroupKFoldConfig(n_folds=2))
    fold = next(i for i, (_, va) in enumerate(plan.folds) if np.isin([1, 5, 9], va).any())
    n_nan = int(np.isin([1, 5, 9], plan.folds[fold][1]).sum())
    with pytest.raises(ValueError, match=rf"train fold {fold} \(slope15\).* NaN for {n_nan} of "
                                         rf"{len(plan.folds[fold][1])} rows.*nulls"):
        train_run(tmp_path, df, plan)


def test_work0015_purged_rows_stay_nan_without_raising(host, tmp_path):
    """Rows no fold validates are not a backend failure: they stay NaN in the OOF."""
    df = table(40)
    plan = FoldPlan(folds=[(np.arange(0, 10), np.arange(20, 30)), (np.arange(30, 40), np.arange(0, 10))],
                    plan_hash="h")  # pickled before split_rows_hash: read with .get
    store, result = train_run(tmp_path, df, plan)
    oof = store.load(result["artifacts"]["oof_preds"].content_hash)["prediction"].to_numpy()
    assert np.isnan(oof).sum() == 20
    assert result["manifests"][0]["meta"]["split_rows_hash"] is None


def seed_eval(store, model, oof, plan, validation):
    return [
        store.save(model, "model", ext="joblib"),
        store.save(oof, "oof_preds"),
        store.save(plan, "fold_plan", ext="joblib"),
        store.save(validation, "feature_validation"),
        store.save(pl.DataFrame(schema=HISTORY_SCHEMA), "train_history"),
        store.save(pl.DataFrame(schema=IMPORTANCE_SCHEMA), "feature_importance"),
    ]


def test_work0015_nan_holdout_raises_in_tabular_evaluate(host, tmp_path):
    from host15 import Slope

    full = Slope()
    full.fit(table(40), table(40)["target"].to_numpy(), {})
    oof = pl.DataFrame({"prediction": np.linspace(0, 1, 40), "target": np.linspace(0, 2, 40)})
    plan = build_group_plan(None, 40, GroupKFoldConfig(n_folds=2))
    store = LocalCasStore(tmp_path / "store")
    seeds = seed_eval(store, {"full": full}, oof, plan, table(20, nan_rows=[3, 4], seed=1))
    with pytest.raises(ValueError, match=r"evaluate holdout.* NaN for 2 of 20 rows"):
        Pipeline([TabularEvalStep()], store, tmp_path / "m", {}).run(seeds=seeds)


def test_work0015_nan_holdout_raises_in_numerai_evaluate(host, tmp_path):
    from host15 import Slope

    def with_era(df):
        return df.with_columns(pl.Series("era", [f"{i // 5:03d}" for i in range(df.height)]))

    train = with_era(table(40))
    full = Slope()
    full.fit(train, train["target"].to_numpy(), {})
    oof = train.select("era", "target").with_columns(pl.Series("prediction", full.predict(train)))
    plan = build_plan(train["era"], CVConfig(n_folds=2, purge_eras=0, embargo_eras=0))
    store = LocalCasStore(tmp_path / "store")
    seeds = [
        store.save({"full": full}, "model", ext="joblib"),
        store.save(oof, "oof_preds"),
        store.save(plan, "fold_plan", ext="joblib"),
        store.save(train, "feature_table"),
        store.save(with_era(table(20, nan_rows=[7], seed=1)), "feature_validation"),
    ]
    with pytest.raises(ValueError, match=r"evaluate holdout.* NaN for 1 of 20 rows"):
        Pipeline([EvaluateStep()], store, tmp_path / "m", {}).run(seeds=seeds)


def serve_seeds(store, model_dict, frame):
    transformer = FunctionTransformer().fit(np.zeros((2, 1)))
    model = store.save(model_dict, "model", ext="joblib")
    fitted = store.save(transformer, "fitted_transformer", ext="joblib")
    bundle = store.save({"model_name": "m15", "model_hash": model.content_hash,
                         "transformer_hash": fitted.content_hash, "features": ["feature_a"],
                         "id_columns": ["row_id"], "plan_hash": "p", "rows_hash": "r"},
                        "model_bundle", ext="json")
    return [bundle, model, fitted, store.save(frame, "input_frame")]


def test_work0015_reexported_host_backend_serves_and_nan_predictions_raise(host, tmp_path):
    df = table(40)
    plan = build_group_plan(None, 40, GroupKFoldConfig(n_folds=2, id_column="row_id"), df["row_id"])
    store, result = train_run(tmp_path, df, plan)
    stored = store.load(result["artifacts"]["model"].content_hash)
    assert stored["backend_module"] == HOST
    # the class lives in the submodule: hashing it (the old rule) would refuse to serve
    assert type(stored["full"]).__module__ == f"{HOST}.impl"
    assert module_code_hash(f"{HOST}.impl") != stored["backend_code"]

    served = Pipeline([PredictStep()], store, tmp_path / "serve", {}).run(
        seeds=serve_seeds(store, stored, table(8, seed=2)))
    (m,) = served["manifests"]
    assert m["status"] == "success" and m["meta"]["rows_hash"] == "r"
    assert store.load(served["artifacts"]["predictions"].content_hash).height == 8

    with pytest.raises(ValueError, match=r"predict: .* NaN for 2 of 8 rows"):
        Pipeline([PredictStep()], store, tmp_path / "serve2", {}).run(
            seeds=serve_seeds(store, stored, table(8, nan_rows=[0, 6], seed=3)))


def test_work0015_model_without_backend_module_falls_back(host, tmp_path):
    """An artifact trained before backend_module existed hashes the class's module."""
    from host15 import Slope

    full = Slope()
    full.fit(table(10), table(10)["target"].to_numpy(), {})
    store = LocalCasStore(tmp_path / "store")
    old = {"full": full, "fold_models": [], "backend_code": module_code_hash(f"{HOST}.impl")}
    result = Pipeline([PredictStep()], store, tmp_path / "m", {}).run(
        seeds=serve_seeds(store, old, table(4, seed=4)))
    assert result["manifests"][0]["status"] == "success"


# ------------------------------------------------------------------ C12 LightGBM


def lgbm_data(n=200, binary=False):
    rng = np.random.default_rng(0)
    X = pl.DataFrame({f"feature_{i}": rng.normal(size=n).astype(np.float32) for i in range(3)})
    y = X["feature_0"].to_numpy() + rng.normal(scale=0.3, size=n)
    return X, ((y > 0).astype(np.float64) if binary else y)


@pytest.mark.parametrize("param", EARLY_STOPPING)
def test_work0015_lightgbm_rejects_early_stopping(param):
    X, y = lgbm_data()
    with pytest.raises(ValueError, match="fold's own validation rows.*out-of-fold"):
        LightGBMBackend().fit(X, y, {param: 5, "n_estimators": 5}, eval_set=(X, y))
    with pytest.raises(ValueError, match="early stopping"):
        LightGBMBackend().fit(X, y, {param: 5})


def test_work0015_lightgbm_contributions_sum_to_raw_prediction():
    X, y = lgbm_data()
    reg = LightGBMBackend()
    reg.fit(X, y, {"n_estimators": 10})
    contrib = reg.contributions(X)
    assert contrib.shape == (X.height, X.width + 1)  # features + bias
    assert np.allclose(contrib.sum(axis=1), reg.predict(X), atol=1e-6)

    X, y = lgbm_data(binary=True)
    clf = LightGBMBinaryBackend()
    clf.fit(X, y, {"n_estimators": 10})
    contrib = clf.contributions(X)
    assert contrib.shape == (X.height, X.width + 1)
    p = clf.predict(X)
    assert np.allclose(contrib.sum(axis=1), np.log(p / (1 - p)), atol=1e-6)  # raw (log-odds)


# ------------------------------------------------------------------ C12 torch

TORCH_PARAMS = {"hidden": [16, 8], "epochs": 1, "batch_size": 32}


def torch_frame(n=64):
    rng = np.random.default_rng(1)
    X = pl.DataFrame({"feature_i8": rng.integers(0, 5, n).astype(np.int8),
                      "feature_f": rng.normal(size=n)})
    return X, (X["feature_f"].to_numpy() * 0.5).astype(np.float32)


@pytest.mark.parametrize("column, bad", [("feature_i8", None), ("feature_f", None),
                                         ("feature_f", float("nan"))])
def test_work0015_torch_nulls_raise_at_fit_and_predict(column, bad):
    X, y = torch_frame()
    broken = X.with_columns(pl.when(pl.int_range(pl.len()) == 3).then(bad)
                            .otherwise(pl.col(column)).cast(X.schema[column]).alias(column))
    with pytest.raises(ValueError, match=rf"torch_mlp fit: .*\['{column}'\]"):
        TorchMLPBackend().fit(broken, y, TORCH_PARAMS)
    backend = TorchMLPBackend()
    backend.fit(X, y, TORCH_PARAMS)
    with pytest.raises(ValueError, match="torch_mlp predict"):
        backend.predict(broken)


def test_work0015_torch_embed_is_the_last_hidden_layer():
    X, y = torch_frame()
    backend = TorchMLPBackend()
    backend.fit(X, y, TORCH_PARAMS)
    before = backend.predict(X)
    emb = backend.embed(X)
    assert emb.shape == (X.height, 8) and emb.dtype == np.float32
    assert (emb >= 0).all()  # after the last hidden ReLU
    # the output layer applied to the embedding is the prediction
    head = backend._model[-1]
    manual = emb @ head.weight.detach().numpy().T + head.bias.detach().numpy()
    assert np.allclose(manual[:, 0], before, atol=1e-5)
    assert np.allclose(backend.predict(X), before)  # embed leaves the model as it was


# ------------------------------------------------------------------ C12 metric direction


def test_work0015_metric_direction_by_token():
    for name in ("auc", "map", "map@5", "ndcg@10", "average_precision", "accuracy", "r2",
                 "corr", "valid_auc", "roc_auc", "valid_average_precision@10", "mean_corr"):
        assert higher_is_better(name), name
    for name in ("mape", "rmse", "l2", "binary_logloss", "mse", "valid_mape", "brier"):
        assert not higher_is_better(name), name
