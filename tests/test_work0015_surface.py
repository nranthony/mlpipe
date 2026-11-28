"""work/0015 C14 — the agent surface: describe, runs, show --run, compare, view.

Demo pipelines (`demo-tabular`) exercise the manifest-reading commands. Views are
tested from custom steps that tag artifacts of every kind with `ctx.put(kind=)`,
so they do not depend on which builtin steps carry kind tags.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from typer.testing import CliRunner

from mlpipe import compare as cmp
from mlpipe import kinds
from mlpipe.cli import app
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.core.manifest import ManifestLog
from mlpipe.core.pipeline import Pipeline
from mlpipe.core.store import LocalCasStore
from mlpipe.views import MAX_POINTS, VIEWS

FAST = ["--set", "train.model.params.n_estimators=20"]


def _invoke(*args):
    return CliRunner().invoke(app, [str(a) for a in args])


def _dirs(base: Path) -> list[str]:
    return ["--store-dir", str(base / "store"), "--manifests-dir", str(base / "manifests")]


def _demo_run(base: Path, tag: str, *sets: str) -> str:
    args = ["run", "--pipeline", "demo-tabular", "--tag", tag, *FAST]
    for s in sets:
        args += ["--set", s]
    result = _invoke(*args, *_dirs(base))
    assert result.exit_code == 0, result.output
    return tag


def _snapshot(*roots: Path) -> dict[str, tuple[int, str]]:
    """Every file under the roots: relative path -> (size, sha256)."""
    out = {}
    for root in roots:
        for p in sorted(root.rglob("*")):
            if p.is_file():
                out[str(p)] = (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
    return out


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Four demo-tabular runs in one store: base, a changed train param, changed
    data rows, and a second run tagged like the changed-param one (all cached)."""
    base = tmp_path_factory.mktemp("surface-demo")
    _demo_run(base, "base")
    _demo_run(base, "alt", "train.model.params.num_leaves=4")
    _demo_run(base, "bigdata", "make.customers=100")
    _demo_run(base, "alt", "train.model.params.num_leaves=4")
    return base


def _run_ids(base: Path, pipeline: str = "demo-tabular") -> dict[str, list[str]]:
    result = _invoke("runs", "--pipeline", pipeline, "--json", "--manifests-dir", base / "manifests")
    assert result.exit_code == 0, result.output
    ids: dict[str, list[str]] = {}
    for r in json.loads(result.stdout)["runs"]:  # newest first
        ids.setdefault(r["tag"], []).append(r["run_id"])
    return ids


# --------------------------------------------------------------------------- describe


def test_work0015_describe_json_has_actual_keys_schema_and_config(tmp_path, monkeypatch):
    # a bound step: describe must show the ACTUAL keys, not the step's own
    (tmp_path / "surface_pipe_describe.py").write_text(
        "from mlpipe.steps.demo import MakeData, Summarize\n"
        "DEFAULT_CONFIG = {'make_b': {'rows': 10, 'seed': 2}, 'summarize': {'factor': 3}}\n"
        "def build_steps():\n"
        "    return [MakeData().bound(name='make_b', keys={'raw_table': 'raw_b'}),\n"
        "            Summarize().bound(keys={'raw_table': 'raw_b'})]\n")
    monkeypatch.chdir(tmp_path)
    result = _invoke("describe", "--pipeline", "surface_pipe_describe", "--json")
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    steps = {s["name"]: s for s in doc["steps"]}
    assert list(steps) == ["make_b", "summarize"]
    assert steps["make_b"]["outputs"] == ["raw_b"]
    assert steps["summarize"]["inputs"] == ["raw_b"]
    assert steps["summarize"]["key_map"] == {"raw_table": "raw_b"}
    assert steps["make_b"]["config_schema"]["properties"]["rows"]["default"] == 100
    assert doc["config"]["summarize"] == {"factor": 3}
    assert [s["name"] for s in doc["serve_steps"]] == ["predict"]
    # the step's effective config is the pipeline's value, not the model default (100)
    assert steps["make_b"]["effective_config"] == {"rows": 10, "seed": 2}
    assert doc["serve_steps"][0]["default_serve_step"] is True
    text = _invoke("describe", "--pipeline", "surface_pipe_describe").output
    assert "rows=10, seed=2" in text and "default serve step; needs a model_bundle and --input" in text
    # --set is applied to the config that is shown
    shifted = json.loads(_invoke("describe", "--pipeline", "surface_pipe_describe", "--json",
                                 "--set", "summarize.factor=9").stdout)
    assert shifted["config"]["summarize"]["factor"] == 9


def test_work0015_describe_text_lists_steps_and_yaml_config():
    result = _invoke("describe", "--pipeline", "demo-tabular")
    assert result.exit_code == 0, result.output
    for needle in ("steps:", "make", "clean_table", "serve steps:", "config:"):
        assert needle in result.output
    config_text = result.output.split("\nconfig:\n", 1)[1]
    assert yaml.safe_load(config_text)["make"]["customers"] == 120


def test_work0015_describe_step_without_config_model_has_null_schema(tmp_path, monkeypatch):
    (tmp_path / "surface_pipe_noconfig.py").write_text(
        "from mlpipe.core.interfaces import Step, StepResult\n"
        "class Plain(Step):\n"
        "    name = 'plain'; inputs = []; outputs = ['x']\n"
        "    def run(self, ctx):\n"
        "        return StepResult(outputs={'x': ctx.put({'a': 1}, 'x', ext='json')})\n"
        "def build_steps():\n"
        "    return [Plain()]\n")
    monkeypatch.chdir(tmp_path)
    doc = json.loads(_invoke("describe", "--pipeline", "surface_pipe_noconfig", "--json").stdout)
    assert doc["steps"][0]["config_schema"] is None


# --------------------------------------------------------------------------- runs


def test_work0015_runs_orders_newest_first_and_limits(demo):
    result = _invoke("runs", "--pipeline", "demo-tabular", "--json", "--manifests-dir", demo / "manifests")
    doc = json.loads(result.stdout)
    assert [r["tag"] for r in doc["runs"]] == ["alt", "bigdata", "alt", "base"]
    first = doc["runs"][0]
    assert len(first["run_id"]) == 32
    # the last 'alt' run was served entirely from cache
    assert first["steps"]["cached"] == 6 and first["steps"]["success"] == 0
    assert doc["runs"][3]["steps"]["success"] == 6
    assert first["plan_hash"] and first["rows_hash"] and first["mixed"] == []
    assert "val_rmse" in first["metrics"]  # plain names: one step logs them
    assert doc["legacy_records_skipped"] == 0
    limited = json.loads(_invoke("runs", "--pipeline", "demo-tabular", "--json", "--limit", "2",
                                 "--manifests-dir", demo / "manifests").stdout)
    assert [r["tag"] for r in limited["runs"]] == ["alt", "bigdata"]


def test_work0015_runs_text_shows_short_ids_and_tags(demo):
    result = _invoke("runs", "--pipeline", "demo-tabular", "--manifests-dir", demo / "manifests")
    assert result.exit_code == 0, result.output
    ids = _run_ids(demo)
    assert ids["base"][0][:8] in result.output
    assert "bigdata" in result.output and " rmse=" in result.output
    assert "fold0_" not in result.output  # bookkeeping metrics stay in --json


def test_work0015_runs_skips_records_without_run_id(tmp_path):
    log = ManifestLog(tmp_path / "manifests")
    log.write(_record("old", None, "success"))
    log.write(_record("new", "r" * 32, "success"))
    doc = json.loads(_invoke("runs", "--pipeline", "p", "--json",
                             "--manifests-dir", tmp_path / "manifests").stdout)
    assert doc["legacy_records_skipped"] == 1 and len(doc["runs"]) == 1


def test_work0015_runs_without_manifests_is_a_usage_error_and_creates_nothing(tmp_path):
    result = _invoke("runs", "--pipeline", "p", "--manifests-dir", tmp_path / "nope")
    assert result.exit_code != 0
    assert not (tmp_path / "nope").exists()


# --------------------------------------------------------------------------- show --run


def _record(step, run_id, status, **extra):
    return {"step": step, "status": status, "signature": "s" * 64, "inputs": {}, "outputs": {},
            "metrics": {}, "meta": {}, "config": {}, "run_id": run_id, "tag": None,
            "ended_at": "2026-11-19T10:00:00+00:00", "started_at": "2026-11-19T10:00:00+00:00",
            "git_commit": None, **extra}


def test_work0015_show_run_by_prefix_and_tag(demo):
    ids = _run_ids(demo)
    base_id = ids["base"][0]
    common = ["--pipeline", "demo-tabular", "--json", *_dirs(demo)]
    by_prefix = json.loads(_invoke("show", *common, "--run", base_id[:10]).stdout)
    assert {r["run_id"] for r in by_prefix} == {base_id}
    by_tag = json.loads(_invoke("show", *common, "--run", "bigdata").stdout)
    assert {r["run_id"] for r in by_tag} == {ids["bigdata"][0]}
    # the runs really differ: different data, different clean_table hash
    assert by_prefix[0]["outputs"]["clean_table"]["hash"] != by_tag[0]["outputs"]["clean_table"]["hash"]


def test_work0015_show_run_tag_on_two_runs_takes_newest_and_says_so(demo):
    ids = _run_ids(demo)
    result = _invoke("show", "--pipeline", "demo-tabular", "--json", *_dirs(demo), "--run", "alt")
    assert result.exit_code == 0, result.output
    assert {r["run_id"] for r in json.loads(result.stdout)} == {ids["alt"][0]}
    assert "matches 2 runs" in result.output  # on stderr, so stdout stays json


def test_work0015_show_run_unknown_selector_errors(demo):
    result = _invoke("show", "--pipeline", "demo-tabular", *_dirs(demo), "--run", "zzzz-nothing")
    assert result.exit_code != 0
    assert "zzzz-nothing" in result.output and "newest runs" in result.output


def test_work0015_show_run_ambiguous_prefix_errors(tmp_path):
    log = ManifestLog(tmp_path / "manifests")
    log.write(_record("make", "abc1" + "0" * 28, "success"))
    log.write(_record("make", "abc2" + "0" * 28, "success"))
    (tmp_path / "store").mkdir()
    common = ["show", "--pipeline", "demo-tabular", *_dirs(tmp_path)]
    ambiguous = _invoke(*common, "--run", "abc")
    assert ambiguous.exit_code != 0 and "ambiguous" in ambiguous.output
    assert _invoke(*common, "--run", "abc1").exit_code == 0


def test_work0015_show_without_run_still_reports_each_steps_latest(demo):
    result = _invoke("show", "--pipeline", "demo-tabular", "--json", *_dirs(demo))
    assert result.exit_code == 0
    assert [r["step"] for r in json.loads(result.stdout)][:2] == ["make", "features"]


# --------------------------------------------------------------------------- compare


def test_work0015_compare_train_param_is_comparable_with_exactly_that_diff(demo):
    result = _invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,bigdata-never", "--json",
                     "--manifests-dir", demo / "manifests")
    assert result.exit_code != 0  # an unknown selector is a usage error
    result = _invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,alt", "--json",
                     "--manifests-dir", demo / "manifests")
    assert result.exit_code == 0, result.output
    doc = json.loads(result.stdout)
    assert doc["verdict"]["status"] == "comparable"
    assert list(doc["config_diff"]) == ["train.model.params.num_leaves"]
    assert sorted(doc["config_diff"]["train.model.params.num_leaves"].values()) == [4, 8]
    assert len(doc["metrics"]) == 2 and all("val_rmse" in m for m in doc["metrics"].values())
    assert "val_rmse" in doc["best"]  # comparable runs may name a best value
    assert all(h["plan_hash"] and h["rows_hash"] for h in doc["hashes"].values())


def test_work0015_compare_text_output(demo):
    result = _invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,alt",
                     "--manifests-dir", demo / "manifests")
    assert result.exit_code == 0
    for needle in ("metrics", "config diff:", "train.model.params.num_leaves", "verdict: comparable",
                   "plan_hash=", "rows_hash="):
        assert needle in result.output


def test_work0015_compare_different_rows_is_not_comparable_and_names_no_best(demo):
    result = _invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,bigdata", "--json",
                     "--manifests-dir", demo / "manifests")
    assert result.exit_code == 0  # reports, never gates
    doc = json.loads(result.stdout)
    assert doc["verdict"]["status"] == "not comparable"
    assert "differs" in doc["verdict"]["reason"]
    assert "best" not in doc
    text = _invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,bigdata",
                   "--manifests-dir", demo / "manifests").output
    assert "verdict: not comparable" in text and "*" not in text and "best:" not in text
    assert "make.customers" in doc["config_diff"]


class Score(Step):
    """A scoring step with chosen identity hashes, to build every verdict."""

    name = "score"
    inputs: list[str] = []
    outputs = ["score_report"]

    def __init__(self, value: float, plan: str | None = "p" * 64, rows: str | None = "r" * 64,
                 holdout: str | None = None, metrics: dict | None = None) -> None:
        self.value, self.plan, self.rows, self.holdout = value, plan, rows, holdout
        self.metrics = metrics if metrics is not None else {"rmse": value}

    def run(self, ctx):
        art = ctx.put({"metrics": self.metrics}, "score_report", ext="json", kind=kinds.METRICS)
        for name, v in self.metrics.items():
            ctx.log_metric(name, v)
        ctx.log_meta("plan_hash", self.plan)
        ctx.log_meta("rows_hash", self.rows)
        if self.holdout is not None:  # absent, like a step that has no holdout
            ctx.log_meta("holdout_hash", self.holdout)
        return StepResult(outputs={"score_report": art})


class Split(Step):
    """A split step: logs plan_hash and its own split_rows_hash, never rows_hash."""

    name = "split"
    inputs: list[str] = []
    outputs = ["fold_plan"]

    def run(self, ctx):
        ctx.log_meta("plan_hash", "p" * 64)
        ctx.log_meta("split_rows_hash", "s" * 64)
        return StepResult(outputs={"fold_plan": ctx.put({"folds": 3}, "fold_plan", ext="json")})


def _custom_run(base: Path, steps, tag=None, pipeline="custom"):
    pipe = Pipeline(steps, LocalCasStore(base / "store"), base / "manifests" / pipeline, {}, None)
    pipe.run(tag=tag)


def _compare_json(base: Path, runs: str, *extra):
    result = _invoke("compare", "--pipeline", "custom", "--runs", runs, "--json", *extra,
                     "--manifests-dir", base / "manifests" / "custom")
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_work0015_compare_rows_hash_none_is_row_identity_unverified(tmp_path):
    _custom_run(tmp_path, [Score(0.3, rows=None)], tag="a")
    _custom_run(tmp_path, [Score(0.2, rows=None)], tag="b")
    doc = _compare_json(tmp_path, "a,b")
    assert doc["verdict"]["status"] == "row identity unverified"
    assert "best" not in doc
    text = _invoke("compare", "--pipeline", "custom", "--runs", "a,b",
                   "--manifests-dir", tmp_path / "manifests" / "custom").output
    assert "verdict: row identity unverified" in text


def test_work0015_compare_same_plan_different_rows_is_not_comparable(tmp_path):
    _custom_run(tmp_path, [Score(0.3, rows="1" * 64)], tag="a")
    _custom_run(tmp_path, [Score(0.2, rows="2" * 64)], tag="b")
    doc = _compare_json(tmp_path, "a,b")
    assert doc["verdict"]["status"] == "not comparable" and "rows_hash differs" in doc["verdict"]["reason"]
    assert "best" not in doc


def test_work0015_compare_different_plan_is_not_comparable(tmp_path):
    _custom_run(tmp_path, [Score(0.3, plan="a" * 64)], tag="a")
    _custom_run(tmp_path, [Score(0.2, plan="b" * 64)], tag="b")
    assert _compare_json(tmp_path, "a,b")["verdict"]["status"] == "not comparable"


def test_work0015_compare_identical_hashes_names_the_best_value(tmp_path):
    _custom_run(tmp_path, [Score(0.3)], tag="a")
    _custom_run(tmp_path, [Score(0.2)], tag="b")
    doc = _compare_json(tmp_path, "a,b")
    assert doc["verdict"]["status"] == "comparable"
    runs = {r["tag"]: r["run_id"] for r in doc["runs"]}
    assert doc["best"] == {"rmse": runs["b"]}  # an error metric: lower wins


def test_work0015_compare_run_with_disagreeing_steps_is_mixed(tmp_path):
    class Other(Score):
        name = "score_two"
        outputs = ["score_report_two"]

        def run(self, ctx):
            art = ctx.put({"metrics": {}}, "score_report_two", ext="json", kind=kinds.METRICS)
            ctx.log_meta("plan_hash", self.plan)
            ctx.log_meta("rows_hash", self.rows)
            return StepResult(outputs={"score_report_two": art})

    _custom_run(tmp_path, [Score(0.3), Other(0.3, plan="z" * 64)], tag="a")
    _custom_run(tmp_path, [Score(0.2)], tag="b")
    doc = _compare_json(tmp_path, "a,b")
    assert doc["verdict"]["status"] == "not comparable" and "mixed" in doc["verdict"]["reason"]
    assert doc["hashes"][next(r["run_id"] for r in doc["runs"] if r["tag"] == "a")]["mixed"]


def test_work0015_metric_names_are_namespaced_only_when_steps_collide(tmp_path):
    class Second(Score):
        name = "score_two"
        outputs = ["score_report_two"]

        def run(self, ctx):
            ctx.log_metric("rmse", self.value + 1)
            ctx.log_metric("only_here", 1.0)
            return StepResult(outputs={"score_report_two": ctx.put({"x": 1}, "score_report_two", ext="json")})

    _custom_run(tmp_path, [Score(0.3), Second(0.3)], tag="a")
    log = ManifestLog(tmp_path / "manifests" / "custom")
    runs, _ = cmp.group_runs(log.entries())
    named = cmp.run_metrics(runs)[runs[0].run_id]
    assert named == {"score.rmse": 0.3, "score_two.rmse": 1.3, "only_here": 1.0}


def test_work0015_compare_one_run_without_two_scoring_steps_is_a_usage_error(demo):
    # "base,base" is ONE run: arms mode, and demo-tabular has a single scoring step
    result = _invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,base",
                     "--manifests-dir", demo / "manifests")
    assert result.exit_code != 0 and "scoring step" in result.output


def test_work0015_compare_out_writes_a_page_with_labels_and_hashes(demo, tmp_path):
    page = tmp_path / "out" / "cmp.html"
    result = _invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,alt", "--out", page,
                     "--manifests-dir", demo / "manifests")
    assert result.exit_code == 0, result.output
    html = page.read_text()
    ids = _run_ids(demo)
    for run_id in (ids["base"][0], ids["alt"][0]):
        assert run_id[:8] in html
    doc = json.loads(_invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,alt", "--json",
                             "--manifests-dir", demo / "manifests").stdout)
    plan = next(iter(doc["hashes"].values()))["plan_hash"]
    rows = next(iter(doc["hashes"].values()))["rows_hash"]
    assert plan in html and rows in html  # Sources lists the full hashes
    assert "Verdict: comparable" in html and "train.model.params.num_leaves" in html
    assert "Plotly" in html  # a figure is embedded


def test_work0015_compare_not_comparable_page_names_no_best(demo, tmp_path):
    page = tmp_path / "cmp.html"
    _invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,bigdata", "--out", page,
            "--manifests-dir", demo / "manifests")
    html = page.read_text()
    assert "Verdict: not comparable" in html and "No run is named best" in html
    metrics_table = html.split("<h2>Metrics</h2>", 1)[1].split("<table>", 1)[1].split("</table>", 1)[0]
    assert " *" not in metrics_table


def test_work0015_compare_and_runs_leave_store_and_manifests_untouched(demo, tmp_path):
    before = _snapshot(demo / "store", demo / "manifests")
    _invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,alt", "--out", tmp_path / "a.html",
            "--manifests-dir", demo / "manifests")
    _invoke("runs", "--pipeline", "demo-tabular", "--manifests-dir", demo / "manifests")
    assert _snapshot(demo / "store", demo / "manifests") == before


# --------------------------------------------------------------------------- views


def _binary_preds(rng, n):
    p = rng.random(n)
    y = (p + rng.normal(0, 0.3, n) > 0.5).astype(float)
    return pl.DataFrame({"id": np.arange(n), "prediction": p, "y": y})


class Emit(Step):
    """One artifact of every kind with a registered view, plus an unknown kind."""

    name = "emit"
    inputs: list[str] = []
    outputs = ["preds_bin", "preds_reg", "curves", "importance", "attribution", "embedding",
               "assignments", "edges", "edges_big", "series", "matrix_pq", "matrix_npy", "score",
               "weird"]

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def run(self, ctx):
        rng = np.random.default_rng(self.seed)
        n = 300
        reg_p = rng.normal(size=n)
        cluster = rng.integers(0, 3, n)
        edges = pl.DataFrame({"source": rng.integers(0, 15, 60), "target": rng.integers(0, 15, 60),
                              "weight": rng.random(60)})
        big = pl.DataFrame({"source": rng.integers(0, 400, 900), "target": rng.integers(0, 400, 900)})
        curve_rows = [(f, i, s, "rmse", 1.0 / (i + 1) + 0.1 * (s == "valid") + 0.01 * self.seed)
                      for f in range(2) for i in range(20) for s in ("train", "valid")]
        puts = {
            "preds_bin": (_binary_preds(rng, n), kinds.PREDICTIONS),
            "preds_reg": (pl.DataFrame({"id": np.arange(n), "prediction": reg_p,
                                        "y": reg_p + rng.normal(0, 0.5, n)}), kinds.PREDICTIONS),
            "curves": (pl.DataFrame(curve_rows, schema=["fold", "iteration", "split", "metric", "value"],
                                    orient="row"), kinds.CURVES),
            "importance": (pl.DataFrame({"model": ["fold0"] * 4 + ["full"] * 4,
                                         "feature": list("abcd") * 2,
                                         "gain": rng.random(8)}), kinds.IMPORTANCE),
            "attribution": (pl.DataFrame({"feature": list("abcdef"), "mean_abs": rng.random(6),
                                          "mean": rng.normal(size=6)}), kinds.ATTRIBUTION),
            "embedding": (pl.DataFrame({"id": np.arange(n), "group": [f"g{c}" for c in cluster],
                                        "score": rng.random(n),
                                        **{f"e{j}": rng.normal(size=n) + cluster for j in range(4)}}),
                          kinds.EMBEDDING),
            "assignments": (pl.DataFrame({"id": np.arange(n), "label": [f"L{c % 2}" for c in cluster],
                                          "cluster": cluster}), kinds.ASSIGNMENTS),
            "edges": (edges, kinds.GRAPH_EDGES),
            "edges_big": (big, kinds.GRAPH_EDGES),
            "series": (pl.DataFrame({"t": np.arange(50), "a": rng.normal(size=50).cumsum(),
                                     "b": rng.normal(size=50).cumsum()}), kinds.SERIES),
            "matrix_pq": (pl.DataFrame({"row": list("xyz"), "c0": rng.normal(size=3),
                                        "c1": rng.normal(size=3)}), kinds.MATRIX),
            "matrix_npy": (rng.normal(size=(5, 4)), kinds.MATRIX),
            "score": ({"metrics": {"rmse": 0.3 + 0.1 * self.seed, "n_rows": 300.0},
                       "plan_hash": "p" * 64, "rows_hash": "r" * 64}, kinds.METRICS),
            "weird": (pl.DataFrame({"a": [1]}), "my_own_kind"),
        }
        ctx.log_meta("plan_hash", "p" * 64)
        ctx.log_meta("rows_hash", "r" * 64)
        outs = {}
        for key, (obj, kind) in puts.items():
            ext = "json" if key == "score" else "npy" if key == "matrix_npy" else "parquet"
            outs[key] = ctx.put(obj, key, ext=ext, kind=kind)
        return StepResult(outputs=outs)


@pytest.fixture()
def emitted(tmp_path):
    _custom_run(tmp_path, [Emit(0)], tag="one")
    _custom_run(tmp_path, [Emit(1)], tag="two")
    return tmp_path


def _view(base: Path, out: Path, *extra):
    return _invoke("view", "--pipeline", "custom", "--out", out, *extra,
                   "--store-dir", base / "store", "--manifests-dir", base / "manifests" / "custom")


def test_work0015_view_renders_every_registered_kind_and_lists_the_rest(emitted, tmp_path):
    page = tmp_path / "v.html"
    result = _view(emitted, page, "--runs", "one")
    assert result.exit_code == 0, result.output
    html = page.read_text()
    # preds_bin and preds_reg are two outputs of one kind: overlaid, so (one is not
    # binary) one regression view; the ROC is tested on preds_bin alone below
    for heading in ("Predicted vs actual", "Residuals", "Training curves: rmse",
                    "Feature importance", "Attribution: top", "Embedding PCA", "Cluster sizes",
                    "Cluster composition by label", "Adjacency:", "Degree distribution", "Series",
                    "Matrix:", "Metrics"):
        assert heading in html, heading
    assert "no view for kind my_own_kind" in html
    assert "Comparability" not in html  # one run: no verdict
    # every artifact it read is cited by full hash
    log = ManifestLog(emitted / "manifests" / "custom")
    outputs = log.entries()[0]["outputs"]
    for key in ("preds_bin", "edges", "score"):
        assert outputs[key] in html


def test_work0015_view_overlays_two_runs_and_shows_the_verdict(emitted, tmp_path):
    page = tmp_path / "v.html"
    result = _view(emitted, page, "--runs", "one,two", "--key", "preds_bin", "--key", "score")
    assert result.exit_code == 0, result.output
    html = page.read_text()
    assert "one" in html and "two" in html and "Comparability: comparable" in html
    # both runs are traces of the one ROC figure
    assert html.count("AUC") >= 2
    assert "Embedding PCA" not in html  # --key filtered the rest out


def test_work0015_view_defaults_to_the_latest_run_and_default_out(emitted, monkeypatch):
    monkeypatch.chdir(emitted)
    result = _invoke("view", "--pipeline", "custom", "--key", "score", "--store-dir", "store",
                     "--manifests-dir", "manifests/custom")
    assert result.exit_code == 0, result.output
    written = list((emitted / "reports" / "custom").glob("*-view-*.html"))
    assert len(written) == 1
    assert "(two)" in written[0].read_text()


def test_work0015_view_unknown_key_is_a_usage_error(emitted, tmp_path):
    result = _view(emitted, tmp_path / "v.html", "--key", "nonesuch")
    assert result.exit_code != 0 and "no kind-tagged outputs" in result.output


def test_work0015_view_unknown_kind_only_is_listed_not_fatal(emitted, tmp_path):
    page = tmp_path / "v.html"
    result = _view(emitted, page, "--key", "weird")
    assert result.exit_code == 0, result.output
    assert "no view for kind my_own_kind" in page.read_text()


def test_work0015_view_embedding_colour_by_category_number_and_missing(emitted, tmp_path):
    for color, expect in (("group", "g0"), ("score", "colorbar"), ("nonesuch", "uncoloured")):
        page = tmp_path / f"{color}.html"
        result = _view(emitted, page, "--runs", "one", "--key", "embedding", "--color", color)
        assert result.exit_code == 0, result.output
        assert expect in page.read_text(), color


def test_work0015_view_leaves_store_and_manifests_untouched(emitted, tmp_path):
    before = _snapshot(emitted / "store", emitted / "manifests")
    assert _view(emitted, tmp_path / "v.html", "--runs", "one,two").exit_code == 0
    assert _snapshot(emitted / "store", emitted / "manifests") == before


def test_work0015_view_without_a_store_creates_none(emitted, tmp_path):
    result = _invoke("view", "--pipeline", "custom", "--out", tmp_path / "v.html",
                     "--store-dir", tmp_path / "no-store", "--manifests-dir", emitted / "manifests" / "custom")
    assert result.exit_code != 0 and not (tmp_path / "no-store").exists()


def test_work0015_view_a_broken_artifact_is_reported_not_fatal(emitted, tmp_path):
    class Broken(Step):
        name = "broken"
        inputs: list[str] = []
        outputs = ["bad"]

        def run(self, ctx):  # tagged curves but not curves-shaped
            return StepResult(outputs={"bad": ctx.put(pl.DataFrame({"x": [1]}), "bad", kind=kinds.CURVES)})

    _custom_run(tmp_path, [Broken()], tag="b")
    page = tmp_path / "v.html"
    result = _invoke("view", "--pipeline", "custom", "--out", page, "--store-dir", tmp_path / "store",
                     "--manifests-dir", tmp_path / "manifests" / "custom")
    assert result.exit_code == 0 and "missing column" in page.read_text()


def test_work0015_views_sample_to_a_cap_and_are_deterministic():
    rng = np.random.default_rng(3)
    n = MAX_POINTS * 4
    reg = pl.DataFrame({"prediction": rng.normal(size=n), "y": rng.normal(size=n)})
    emb = pl.DataFrame({"e0": rng.normal(size=n), "e1": rng.normal(size=n), "e2": rng.normal(size=n)})
    ser = pl.DataFrame({"t": np.arange(n), "a": rng.normal(size=n)})
    for kind, frame in (("predictions", reg), ("embedding", emb), ("series", ser)):
        (_, fig), *_ = VIEWS[kind]({"r": frame})
        sizes = [len(t.x) for t in fig.data if t.x is not None and len(t.x) > 2]
        assert sizes and max(sizes) <= MAX_POINTS, kind
    again = VIEWS["embedding"]({"r": emb})[0][1].data[0]
    first = VIEWS["embedding"]({"r": emb})[0][1].data[0]
    assert np.array_equal(first.x, again.x)  # fixed seed: the same page every time


def test_work0015_binary_vs_regression_is_decided_by_target_values():
    rng = np.random.default_rng(0)
    binary = _binary_preds(rng, 200)
    assert [h for h, _ in VIEWS["predictions"]({"a": binary})] == ["ROC", "Calibration"]
    cont = binary.with_columns(pl.col("y") + 0.5)
    assert [h for h, _ in VIEWS["predictions"]({"a": cont})] == ["Predicted vs actual", "Residuals"]
    # one non-binary run makes the whole overlay a regression view
    mixed = VIEWS["predictions"]({"a": binary, "b": cont})
    assert mixed[0][0] == "Predicted vs actual"


def test_work0015_graph_edges_switches_to_degree_histogram_above_200_nodes():
    small = pl.DataFrame({"source": [0, 1, 2], "target": [1, 2, 0]})
    big = pl.DataFrame({"source": list(range(250)), "target": list(range(1, 251))})
    assert VIEWS["graph_edges"]({"s": small})[0][0].startswith("Adjacency")
    assert VIEWS["graph_edges"]({"b": big})[0][0].startswith("Degree distribution")


def test_work0015_every_registered_view_kind_is_a_known_kind():
    assert set(VIEWS) <= set(kinds.KNOWN)
    assert set(VIEWS) == {"predictions", "curves", "importance", "attribution", "embedding",
                          "assignments", "graph_edges", "series", "matrix", "metrics", "records"}


def test_work0015_cli_import_stays_cheap():
    # the CLI must not import plotly (or the surface modules) until a command needs it
    import subprocess
    import sys

    code = "import sys, mlpipe.cli; print('plotly' in sys.modules, 'mlpipe.views' in sys.modules)"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]


# --------------------------------------------------------------------------- fix pass: verdict, hashes


def test_work0015_compare_split_step_does_not_spoil_row_identity(tmp_path):
    # split steps log plan_hash + split_rows_hash: they must not make rows_hash "unverified"
    _custom_run(tmp_path, [Split(), Score(0.3)], tag="a")
    _custom_run(tmp_path, [Split(), Score(0.2)], tag="b")
    doc = _compare_json(tmp_path, "a,b")
    assert doc["verdict"]["status"] == "comparable", doc["verdict"]
    assert all(h["rows_hash"] == "r" * 64 and not h["mixed"] for h in doc["hashes"].values())


def test_work0015_compare_holdout_hash_must_match_where_present(tmp_path):
    _custom_run(tmp_path, [Score(0.3, holdout="h" * 64)], tag="a")
    _custom_run(tmp_path, [Score(0.2, holdout="h" * 64)], tag="same")
    _custom_run(tmp_path, [Score(0.1, holdout="i" * 64)], tag="other")
    _custom_run(tmp_path, [Score(0.4)], tag="none")
    ok = _compare_json(tmp_path, "a,same")
    assert ok["verdict"]["status"] == "comparable" and "holdout_hash" in ok["verdict"]["reason"]
    assert all(h["holdout_hash"] == "h" * 64 for h in ok["hashes"].values())
    differs = _compare_json(tmp_path, "a,other")
    assert differs["verdict"]["status"] == "not comparable" and "holdout_hash differs" in differs["verdict"]["reason"]
    assert "best" not in differs
    unverified = _compare_json(tmp_path, "a,none")
    assert unverified["verdict"]["status"] == "row identity unverified"
    assert "holdout identity unverified" in unverified["verdict"]["reason"] and "best" not in unverified
    # no run has a holdout: nothing to check, still comparable
    _custom_run(tmp_path, [Score(0.5)], tag="none2")
    assert _compare_json(tmp_path, "none,none2")["verdict"]["status"] == "comparable"


def test_work0015_compare_run_with_two_holdout_hashes_is_mixed(tmp_path):
    class Other(Score):
        name = "score_two"
        outputs = ["score_report_two"]

        def run(self, ctx):
            ctx.log_meta("plan_hash", self.plan)
            ctx.log_meta("rows_hash", self.rows)
            ctx.log_meta("holdout_hash", "z" * 64)
            return StepResult(outputs={"score_report_two": ctx.put({"x": 1}, "score_report_two", ext="json")})

    _custom_run(tmp_path, [Score(0.3, holdout="h" * 64), Other(0.3)], tag="a")
    _custom_run(tmp_path, [Score(0.2, holdout="h" * 64)], tag="b")
    doc = _compare_json(tmp_path, "a,b")
    assert doc["verdict"]["status"] == "not comparable" and "holdout_hash" in doc["verdict"]["reason"]


# --------------------------------------------------------------------------- fix pass: best


def test_work0015_metric_direction_is_three_valued():
    from mlpipe.steps.charts import higher_is_better, metric_direction

    for name in ("sharpe", "precision", "recall", "f1", "valid_f1", "auc", "corr"):
        assert metric_direction(name) is True, name
    for name in ("rmse", "mae", "mape", "log_loss", "valid_logloss", "brier", "loss", "error",
                 "max_drawdown", "exposure", "l2"):
        assert metric_direction(name) is False, name
    for name in ("mystery", "n_rows", "coverage"):
        assert metric_direction(name) is None, name
    assert higher_is_better("sharpe") and not higher_is_better("rmse") and not higher_is_better("mystery")


def test_work0015_best_by_metric_rules():
    nan = float("nan")
    best = cmp.best_by_metric({
        "a": {"sharpe": 1.0, "rmse": 0.5, "mystery": 1.0, "loss": nan, "f1": 0.7, "n_rows": 5, "val_n_eras": 3,
              "best_iteration_l2": 10, "mae": 0.2, "recall": 0.5},
        "b": {"sharpe": 2.0, "rmse": 0.4, "mystery": 2.0, "loss": 0.1, "f1": 0.7, "n_rows": 6, "val_n_eras": 4,
              "best_iteration_l2": 12, "recall": 0.6},
    })
    assert best == {"sharpe": "b", "rmse": "b", "recall": "b"}
    # unknown direction, NaN, tie, count-like (by token) and missing in one run: no best
    three = cmp.best_by_metric({"a": {"rmse": 0.3}, "b": {"rmse": 0.3}, "c": {"rmse": 0.4}})
    assert three == {}  # the best value is shared; "first wins" would be a coin flip
    assert cmp.best_by_metric({"a": {"rmse": 0.5}, "b": {"rmse": 0.2}, "c": {"rmse": 0.5}}) == {"rmse": "b"}


def test_work0015_compare_names_the_higher_sharpe_not_the_lower(tmp_path):
    _custom_run(tmp_path, [Score(0, metrics={"sharpe": 1.0, "rmse": 0.4, "n_rows": 10})], tag="a")
    _custom_run(tmp_path, [Score(0, metrics={"sharpe": 2.0, "rmse": 0.5, "n_rows": 11})], tag="b")
    doc = _compare_json(tmp_path, "a,b")
    runs = {r["tag"]: r["run_id"] for r in doc["runs"]}
    assert doc["best"] == {"sharpe": runs["b"], "rmse": runs["a"]}


# --------------------------------------------------------------------------- fix pass: config diff


def _runs_of(*records):
    return cmp.group_runs(list(records))[0]


def _rec(step, run_id, sig, **extra):
    base = {"signature": sig, "config_hash": "c-" + step, "params": {}, "bind": {}, "pipeline": {},
            "inputs": {}}
    return _record(step, run_id, "success", **(base | extra))


def test_work0015_config_diff_covers_params_bind_pipeline_and_names_the_cause_of_each_step():
    a = ["a" * 32, "b" * 32]
    runs = _runs_of(
        _rec("make", a[0], "m1"), _rec("same", a[0], "s1"),
        _rec("tr", a[0], "t1", params={"depth": 2}, bind={"x": "k1"}, pipeline={"branches": ["p"]}),
        _rec("conf", a[0], "f1"), _rec("inp", a[0], "i1", inputs={"raw": "h1"}), _rec("code", a[0], "c1"),
        _rec("old", a[0], "o1"),
        _rec("make", a[1], "m1"), _rec("same", a[1], "s1"),
        _rec("tr", a[1], "t2", params={"depth": 3}, bind={"x": "k2"}, pipeline={"branches": ["p", "q"]}),
        _rec("conf", a[1], "f2", config_hash="c-other"), _rec("inp", a[1], "i2", inputs={"raw": "h2"}),
        _rec("code", a[1], "c2"), _rec("blend", a[1], "b1", params={"w": 1}),
    )
    c = cmp.compare(runs)
    diff = c["config_diff"]
    assert set(diff) == {"tr.params.depth", "tr.bind.x", "pipeline.branches"}
    assert sorted(diff["tr.params.depth"].values()) == [2, 3]
    # a step in only one run is ONE entry, not a pad of <absent> leaves
    assert c["steps_only_in"] == {"old": [a[0]], "blend": [a[1]]}
    assert not any(p.startswith(("blend", "old")) for p in diff)
    assert "<absent>" not in str(diff)
    assert c["steps_differ"] == {"tr": "params/keys", "conf": "config", "inp": "inputs", "code": "code"}
    assert c["code_differs"] == ["code"] and c["mode"] == "runs"
    assert "same" not in c["steps_differ"]


def test_work0015_compare_text_flags_code_differences_and_missing_steps(tmp_path):
    log = ManifestLog(tmp_path / "m")
    meta = {"plan_hash": "p" * 64, "rows_hash": "r" * 64}
    for rid, sig, extra in (("a" * 32, "c1", ()), ("b" * 32, "c2", (("blend", "b1"),))):
        log.write(_rec("code", rid, sig, meta=meta, metrics={"rmse": 0.3 if rid[0] == "a" else 0.2}))
        for step, s in extra:
            log.write(_rec(step, rid, s))
    result = _invoke("compare", "--pipeline", "p", "--runs", "aaaa,bbbb", "--manifests-dir", tmp_path / "m")
    out = result.output
    assert result.exit_code == 0, out
    assert "CODE DIFFERS in step(s) code" in out
    assert "step blend: only in run bbbbbbbb" in out
    assert "steps whose computation differs" in out and "code: code" in out
    assert "verdict: comparable" in out  # code never changes the verdict
    doc = json.loads(_invoke("compare", "--pipeline", "p", "--runs", "aaaa,bbbb", "--json",
                             "--manifests-dir", tmp_path / "m").stdout)
    assert doc["code_differs"] == ["code"] and doc["verdict"]["status"] == "comparable"
    page = tmp_path / "p.html"
    _invoke("compare", "--pipeline", "p", "--runs", "aaaa,bbbb", "--out", page, "--manifests-dir", tmp_path / "m")
    assert "Code differs" in page.read_text() and "Steps whose computation differs" in page.read_text()


# --------------------------------------------------------------------------- fix pass: arms


def _arm(value, name, **kw):
    return Score(value, **kw).bound(name=name, keys={"score_report": f"report_{name}"})


def test_work0015_compare_one_run_compares_its_scoring_steps_as_arms(tmp_path):
    steps = [Split(), _arm(0, "score_a", metrics={"sharpe": 1.0, "rmse": 0.5, "n_rows": 9}),
             _arm(0, "score_b", metrics={"sharpe": 2.0, "rmse": 0.4, "n_rows": 9})]
    _custom_run(tmp_path, steps, tag="arms")
    doc = _compare_json(tmp_path, "arms")
    assert doc["mode"] == "arms"
    assert [r["run_id"] for r in doc["runs"]] == ["score_a", "score_b"]  # split is no arm
    assert doc["metrics"]["score_b"]["sharpe"] == 2.0  # plain names, columns are the steps
    assert doc["verdict"]["status"] == "comparable"
    assert doc["best"] == {"sharpe": "score_b", "rmse": "score_b"}  # n_rows ties anyway and is a count
    assert doc["run"]["tag"] == "arms" and doc["config_diff"] == {} and doc["code_differs"] == []
    text = _invoke("compare", "--pipeline", "custom", "--runs", "arms",
                   "--manifests-dir", tmp_path / "manifests" / "custom").output
    assert "arms of run" in text and "score_b" in text and "verdict: comparable" in text
    page = tmp_path / "arms.html"
    assert _invoke("compare", "--pipeline", "custom", "--runs", "arms", "--out", page,
                   "--manifests-dir", tmp_path / "manifests" / "custom").exit_code == 0
    assert "score_a" in page.read_text()


def test_work0015_compare_arms_with_different_rows_name_no_best(tmp_path):
    _custom_run(tmp_path, [_arm(0.3, "score_a", rows="1" * 64), _arm(0.2, "score_b", rows="2" * 64)], tag="x")
    doc = _compare_json(tmp_path, "x")
    assert doc["verdict"]["status"] == "not comparable" and "best" not in doc


def test_work0015_compare_two_runs_stays_run_vs_run(tmp_path):
    _custom_run(tmp_path, [Score(0.3)], tag="a")
    _custom_run(tmp_path, [Score(0.2)], tag="b")
    assert _compare_json(tmp_path, "a,b")["mode"] == "runs"


# --------------------------------------------------------------------------- fix pass: run output


def test_work0015_run_prints_a_summary_line_and_json(tmp_path):
    common = ["--pipeline", "demo-tabular", *FAST, *_dirs(tmp_path)]
    first = _invoke("run", *common, "--tag", "summ")
    assert first.exit_code == 0, first.output
    last = first.output.strip().splitlines()[-1]
    assert last.startswith("run ") and "tag=summ : 6 steps (6 success, 0 cached)" in last
    assert len(last.split()[1]) == 8
    second = _invoke("run", *common, "--json")
    assert second.exit_code == 0, second.output
    doc = json.loads(second.stdout)
    assert len(doc["run_id"]) == 32 and doc["tag"] is None
    assert [s["step"] for s in doc["steps"]][:2] == ["make", "features"]
    assert all(s["status"] == "cached" and len(s["signature"]) == 64 for s in doc["steps"])
    assert any(s["metrics"] for s in doc["steps"]) and len(next(iter(doc["steps"][0]["outputs"].values()))) == 64
    third = _invoke("run", *common, "--tag", "again")
    assert "tag=again : 6 steps (0 success, 6 cached)" in third.output.splitlines()[-1]


# --------------------------------------------------------------------------- fix pass: show, describe, _load


STRUCT = (
    "from mlpipe.core.config import StrictConfig\n"
    "from mlpipe.steps.demo import MakeData, Summarize\n"
    "class PC(StrictConfig):\n"
    "    flip: bool = False\n"
    "PIPELINE_CONFIG = PC\n"
    "DEFAULT_CONFIG = {'make_data': {'rows': 10}, 'summarize': {'factor': 2}}\n"
    "def build_steps(cfg):\n"
    "    steps = [MakeData(), Summarize()]\n"
    "    return steps[::-1] if cfg.get('pipeline', {}).get('flip') else steps\n"
)


def test_work0015_show_applies_set_so_a_config_shaped_pipeline_keeps_its_order(tmp_path, monkeypatch):
    (tmp_path / "surface_pipe_struct.py").write_text(STRUCT)
    monkeypatch.chdir(tmp_path)
    run = _invoke("run", "--pipeline", "surface_pipe_struct", *_dirs(tmp_path))
    assert run.exit_code == 0, run.output
    base = ["show", "--pipeline", "surface_pipe_struct", "--json", *_dirs(tmp_path)]
    assert [r["step"] for r in json.loads(_invoke(*base).stdout)] == ["make_data", "summarize"]
    flipped = _invoke(*base, "--set", "pipeline.flip=true")
    assert [r["step"] for r in json.loads(flipped.stdout)] == ["summarize", "make_data"]


def test_work0015_load_validates_the_pipeline_dict_against_pipeline_config(tmp_path, monkeypatch):
    (tmp_path / "surface_pipe_struct.py").write_text(STRUCT)
    monkeypatch.chdir(tmp_path)
    typo = _invoke("describe", "--pipeline", "surface_pipe_struct", "--set", "pipeline.brnaches=1")
    assert typo.exit_code != 0 and "brnaches" in typo.output
    assert _invoke("describe", "--pipeline", "surface_pipe_struct", "--set", "pipeline.flip=true").exit_code == 0
    wrong = _invoke("describe", "--pipeline", "surface_pipe_struct", "--set", "pipeline.flip=maybe")
    assert wrong.exit_code != 0


def test_work0015_load_rejects_structure_for_a_pipeline_that_takes_none(tmp_path, monkeypatch):
    (tmp_path / "surface_pipe_plain.py").write_text(
        "from mlpipe.steps.demo import MakeData\n"
        "def build_steps():\n    return [MakeData()]\n")
    monkeypatch.chdir(tmp_path)
    import typer

    from mlpipe.cli import _load

    # called directly: the CLI box wraps the message across lines
    with pytest.raises(typer.BadParameter, match="takes no structure parameters"):
        _load("surface_pipe_plain", None, ["pipeline.x=1"])
    assert _invoke("describe", "--pipeline", "surface_pipe_plain", "--set", "pipeline.x=1").exit_code == 2
    assert _invoke("describe", "--pipeline", "surface_pipe_plain").exit_code == 0


# --------------------------------------------------------------------------- fix pass: predict, promote


BOUND = (
    "import numpy as np\n"
    "from mlpipe.core.interfaces import Step, StepResult\n"
    "from mlpipe.steps import demo_tabular as d\n"
    "from mlpipe.steps.predict import PredictStep\n"
    "DEFAULT_CONFIG = d.DEFAULT_CONFIG\n"
    "def build_steps():\n    return d.build_steps()\n"
    "class Src(Step):\n"
    "    name = 'src'; inputs = []; outputs = ['serve_frame']\n"
    "    def run(self, ctx):\n"
    "        frame = d.customers(3, 9000, np.random.default_rng(1))\n"
    "        return StepResult(outputs={'serve_frame': ctx.put(frame, 'serve_frame')})\n"
    "def build_serve_steps():\n"
    "    return [Src(), PredictStep(frame_key='serve_frame').bound(keys={\n"
    "        'model_bundle': 'bundle_b', 'model': 'model_b', 'fitted_transformer': 'ft_b',\n"
    "        'predictions': 'scored'})]\n"
)


@pytest.fixture()
def bound(tmp_path, monkeypatch):
    (tmp_path / "surface_bound.py").write_text(BOUND)
    monkeypatch.chdir(tmp_path)
    run = _invoke("run", "--pipeline", "surface_bound", *FAST, *_dirs(tmp_path))
    assert run.exit_code == 0, run.output
    shown = json.loads(_invoke("show", "--pipeline", "surface_bound", "--json", *_dirs(tmp_path)).stdout)
    bundle = next(r["outputs"]["model_bundle"]["hash"] for r in shown if r["step"] == "register")
    return tmp_path, bundle


def test_work0015_predict_serves_a_bound_predict_step(bound):
    base, bundle = bound
    from mlpipe.steps import demo_tabular as d

    infile = base / "in.parquet"
    d.customers(4, 7000, np.random.default_rng(5)).write_parquet(infile)
    result = _invoke("predict", "--pipeline", "surface_bound", "--bundle", bundle[:12], "--input", infile,
                     "--out", base / "out.parquet", *_dirs(tmp_path := base))
    assert result.exit_code == 0, result.output
    assert pl.read_parquet(tmp_path / "out.parquet").height == 24  # 4 customers x 6 rows
    # the source step's own frame, without --input, also serves
    again = _invoke("predict", "--pipeline", "surface_bound", "--bundle", bundle[:12],
                    "--out", base / "out2.parquet", *_dirs(base))
    assert again.exit_code == 0, again.output
    assert pl.read_parquet(base / "out2.parquet").height == 18


class _DownTracker:
    def register_model(self, artifact, name):
        raise RuntimeError("registry down")

    def set_alias(self, name, alias, version):
        raise RuntimeError("registry down")


def test_work0015_promote_survives_a_tracker_fault_and_still_pins(bound, monkeypatch):
    base, bundle = bound
    monkeypatch.setattr("mlpipe.cli._make_tracker", lambda top, pipeline: _DownTracker())
    pins = base / "baselines.yaml"
    with pytest.warns(UserWarning, match="register_model failed"):
        result = _invoke("promote", bundle[:12], "--pipeline", "surface_bound", "--baselines", pins,
                         *_dirs(base))
    assert result.exit_code == 0, result.output
    pin = yaml.safe_load(pins.read_text())["surface_bound"]["champion"]
    assert pin["bundle_hash"] == bundle and pin["registry_version"] is None
    records = ManifestLog(base / "manifests").entries()
    assert records[-1]["status"] == "promoted"  # the manifest record is written too


# --------------------------------------------------------------------------- fix pass: views


def test_work0015_embedding_colour_survives_a_run_that_lacks_the_column():
    rng = np.random.default_rng(0)
    base = {f"e{j}": rng.normal(size=40) for j in range(3)}
    plain = pl.DataFrame(base)
    coloured = pl.DataFrame({**base, "group": [f"g{i % 3}" for i in range(40)]})
    (h1, _), (h2, f2) =VIEWS["embedding"]({"a": plain, "b": coloured}, color="group")
    assert "uncoloured" in h1 and "uncoloured" not in h2
    assert len(f2.data) == 3  # one trace per category: the colour was not dropped for run b


def test_work0015_matrix_diverging_scale_is_centred_on_zero():
    fig = VIEWS["matrix"]({"r": np.array([[-1.0, 0.2], [3.0, 0.5]])})[0][1]
    assert fig.data[0].zmid == 0
    positive = VIEWS["matrix"]({"r": np.array([[1.0, 2.0], [3.0, 4.0]])})[0][1]
    assert positive.data[0].zmid is None


def test_work0015_predictions_view_of_all_nan_raises_a_reason_not_a_crash():
    nan = pl.DataFrame({"prediction": [float("nan")] * 3, "y": [1.0, 2.0, 3.0]})
    good = pl.DataFrame({"prediction": [0.1, 0.2, 0.3], "y": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="no finite predictions"):
        VIEWS["predictions"]({"a": nan})
    mixed = VIEWS["predictions"]({"a": nan, "b": good})
    assert "not drawn" in mixed[0][0] and "['a']" in mixed[0][0]


class NanPreds(Step):
    name = "nanpreds"
    inputs: list[str] = []
    outputs = ["preds"]

    def run(self, ctx):
        frame = pl.DataFrame({"prediction": [float("nan")] * 4, "y": [1.0, 2.0, 3.0, 4.0]})
        return StepResult(outputs={"preds": ctx.put(frame, "preds", kind=kinds.PREDICTIONS)})


def test_work0015_view_lists_an_all_nan_predictions_table_as_not_drawn(tmp_path):
    _custom_run(tmp_path, [NanPreds()], tag="n")
    page = tmp_path / "v.html"
    result = _view(tmp_path, page)
    assert result.exit_code == 0 and "1 not drawn" in result.output
    assert "no finite predictions" in page.read_text()


class Branches(Step):
    """Two outputs of one kind in one run, as branches produce."""

    name = "branches"
    inputs: list[str] = []
    outputs = ["oof_preds_plain", "oof_preds_clustered"]

    def run(self, ctx):
        rng = np.random.default_rng(2)
        return StepResult(outputs={k: ctx.put(_binary_preds(rng, 120), k, kind=kinds.PREDICTIONS)
                                   for k in self.outputs})


def test_work0015_view_overlays_several_outputs_of_one_kind_labelled_by_key(tmp_path):
    _custom_run(tmp_path, [Branches()], tag="b")
    page = tmp_path / "v.html"
    result = _view(tmp_path, page)
    assert result.exit_code == 0, result.output
    html = page.read_text()
    import re

    # one ROC section naming both outputs, not one section per output
    assert len(re.findall(r"<h2>(?=[^<]*oof_preds_plain)(?=[^<]*oof_preds_clustered)[^<]*: ROC</h2>", html)) == 1
    assert html.count(": ROC</h2>") == 1
    assert "oof_preds_plain (AUC" in html and "oof_preds_clustered (AUC" in html
    assert "2 figures" in result.output  # ROC + calibration, each carrying both outputs


def test_work0015_view_roc_for_the_binary_output_alone(emitted, tmp_path):
    page = tmp_path / "v.html"
    assert _view(emitted, page, "--runs", "one", "--key", "preds_bin").exit_code == 0
    html = page.read_text()
    assert "ROC" in html and "Calibration" in html
