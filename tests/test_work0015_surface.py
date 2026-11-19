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

    def __init__(self, value: float, plan: str | None = "p" * 64, rows: str | None = "r" * 64) -> None:
        self.value, self.plan, self.rows = value, plan, rows

    def run(self, ctx):
        art = ctx.put({"metrics": {"rmse": self.value}}, "score_report", ext="json", kind=kinds.METRICS)
        ctx.log_metric("rmse", self.value)
        ctx.log_meta("plan_hash", self.plan)
        ctx.log_meta("rows_hash", self.rows)
        return StepResult(outputs={"score_report": art})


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


def test_work0015_compare_needs_two_distinct_runs(demo):
    result = _invoke("compare", "--pipeline", "demo-tabular", "--runs", "base,base",
                     "--manifests-dir", demo / "manifests")
    assert result.exit_code != 0 and "two or more distinct runs" in result.output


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
    for heading in ("ROC", "Calibration", "Predicted vs actual", "Residuals", "Training curves: rmse",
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
                          "assignments", "graph_edges", "series", "matrix", "metrics"}


def test_work0015_cli_import_stays_cheap():
    # the CLI must not import plotly (or the surface modules) until a command needs it
    import subprocess
    import sys

    code = "import sys, mlpipe.cli; print('plotly' in sys.modules, 'mlpipe.views' in sys.modules)"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "False"]
