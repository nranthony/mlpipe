"""work/0015 core (C1–C9): bound steps and instance params in signatures, key
translation, branches, kinds, npy artifacts, config-shaped and project-local
pipelines, the incremental manifest log, and run robustness.

Several tests reproduce a bug from the 2026-11-19 audit that now passes.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from mlpipe import baselines, cli
from mlpipe.cli import app
from mlpipe.compose import branch
from mlpipe.core.config import StrictConfig
from mlpipe.core.interfaces import Step, StepResult
from mlpipe.core.manifest import ManifestLog
from mlpipe.core.pipeline import Pipeline, apply_overrides
from mlpipe.core.signature import (
    CORE_SIGNATURE_VERSION,
    canonical_json,
    code_hash,
    config_hash,
    config_subtree,
    sha256_bytes,
    step_signature,
)
from mlpipe.core.store import LocalCasStore
from mlpipe.gc import collect
from mlpipe.steps.demo import MakeData, Summarize
from mlpipe.steps.predict import PredictStep

# --------------------------------------------------------------------------- helpers


class Scale(Step):
    """Constructor state only: the factor is in no config subtree."""

    name = "scale"
    inputs = ["raw_table"]
    outputs = ["scaled"]

    def __init__(self, factor: int) -> None:
        self.factor = factor

    def run(self, ctx):
        total = int(ctx.get("raw_table")["x"].sum()) * self.factor
        return StepResult(outputs={"scaled": ctx.put({"total": total}, "scaled", ext="json")})


class Echo(Step):
    """Reads its input's hash by its own logical key, as register/predict do."""

    name = "echo"
    inputs = ["summary"]
    outputs = ["echo"]

    def run(self, ctx):
        hashes = ctx.input_hashes(self.inputs)
        art = ctx.put({"summary": hashes["summary"], "data": ctx.get("summary")}, "echo", ext="json")
        return StepResult(outputs={"echo": art})


class Tagged(Step):
    name = "tagged"
    inputs = ["raw_table"]
    outputs = ["score"]

    def run(self, ctx):
        art = ctx.put({"rows": ctx.get("raw_table").height}, "score", ext="json", kind="metrics")
        return StepResult(outputs={"score": art})


class Alias(Step):
    name = "alias"
    inputs = ["score"]
    outputs = ["score_copy"]

    def __init__(self, note: int = 0) -> None:
        self.note = note

    def run(self, ctx):
        return StepResult(outputs={"score_copy": ctx.put_alias("score_copy", "score")})


def finish_upper(scored, bundle):  # a module-level hook for PredictStep(finish=...)
    return scored


def _pipe(tmp_path, steps, config=None, tracker=None) -> Pipeline:
    return Pipeline(steps, LocalCasStore(tmp_path / "store"), tmp_path / "manifests",
                    config or {}, tracker)


def _status(result) -> dict[str, str]:
    return {m["step"]: m["status"] for m in result["manifests"]}


def _invoke(tmp_path, *args):
    return CliRunner().invoke(app, [*args, "--store-dir", str(tmp_path / "store"),
                                    "--manifests-dir", str(tmp_path / "manifests")])


# --------------------------------------------------------------------------- C1


def test_work0015_constructor_argument_change_is_a_cache_miss(tmp_path):
    first = _pipe(tmp_path, [MakeData(), Scale(1)]).run()
    second = _pipe(tmp_path, [MakeData(), Scale(10)]).run()
    assert _status(second) == {"make_data": "cached", "scale": "success"}
    assert first["artifacts"]["scaled"].content_hash != second["artifacts"]["scaled"].content_hash
    assert _status(_pipe(tmp_path, [MakeData(), Scale(10)]).run())["scale"] == "cached"


def test_work0015_predict_finish_hook_moves_the_signature():
    hashes = {k: "0" * 64 for k in PredictStep.inputs}
    plain = step_signature(PredictStep(), hashes, {})
    assert step_signature(PredictStep(finish=finish_upper), hashes, {}) != plain
    assert step_signature(PredictStep(), hashes, {}) == plain


def test_work0015_paramless_step_keeps_its_signature():
    step, cfg, hashes = Summarize(), {"summarize": {"factor": 2}}, {"raw_table": "a" * 64}
    assert step.params() == {} and step.key_map == {}
    old = {  # the payload formula before work/0015, by hand
        "core": CORE_SIGNATURE_VERSION,
        "step": "summarize",
        "code": code_hash(step, cfg),
        "config": config_subtree(cfg, "summarize"),
        "inputs": hashes,
    }
    assert step_signature(step, hashes, cfg) == sha256_bytes(canonical_json(old).encode())
    rebound = step.bound(keys={"raw_table": "raw_b"})
    assert step_signature(rebound, hashes, cfg) != step_signature(step, hashes, cfg)


def test_work0015_unrenderable_param_fails_loud():
    step = Scale(object())
    with pytest.raises(TypeError, match="scale.factor"):
        step_signature(step, {"raw_table": "a" * 64}, {})
    with pytest.raises(TypeError, match="cannot enter the signature"):
        step_signature(Scale(lambda: 1), {"raw_table": "a" * 64}, {})


# --------------------------------------------------------------------------- C1/C2


def test_work0015_bound_runs_one_step_class_twice(tmp_path):
    def steps():
        return [
            MakeData(),
            Summarize().bound("sum_a", {"summary": "summary_a"}),
            Summarize().bound("sum_b", {"summary": "summary_b"}),
            Echo().bound(keys={"summary": "summary_b"}),
        ]

    cfg = {"sum_a": {"factor": 2}, "sum_b": {"factor": 3}}
    result = _pipe(tmp_path, steps(), cfg).run()
    store = LocalCasStore(tmp_path / "store")
    a, b = (store.load(result["artifacts"][k].content_hash)["total"] for k in ("summary_a", "summary_b"))
    assert a * 3 == b * 2 and a > 0
    by_step = {m["step"]: m for m in result["manifests"]}
    assert set(by_step["sum_b"]["outputs"]) == {"summary_b"}  # manifests: actual keys
    assert by_step["echo"]["inputs"] == {"summary_b": result["artifacts"]["summary_b"].content_hash}
    echo = store.load(result["artifacts"]["echo"].content_hash)
    assert echo["summary"] == result["artifacts"]["summary_b"].content_hash and echo["data"]["total"] == b

    again = _pipe(tmp_path, steps(), {**cfg, "sum_b": {"factor": 4}}).run()
    assert _status(again) == {"make_data": "cached", "sum_a": "cached", "sum_b": "success",
                              "echo": "success"}
    with pytest.raises(KeyError, match="no input or output"):
        Summarize().bound(keys={"nope": "x"})


def test_work0015_branch_renames_steps_and_own_keys():
    a = branch([Summarize(), Echo()], "a")
    assert [s.name for s in a] == ["summarize_a", "echo_a"]
    assert a[0].key_map == {"summary": "summary_a"}  # raw_table is upstream: untouched
    assert a[1].key_map == {"summary": "summary_a", "echo": "echo_a"}
    shared = branch([Summarize(), Echo()], "s", shared=["summary"])
    assert shared[0].key_map == {} and shared[1].key_map == {"echo": "echo_s"}


def test_work0015_two_branches_run_in_one_pipeline(tmp_path):
    steps = [MakeData(), *branch([Summarize(), Echo()], "a"), *branch([Summarize(), Echo()], "b")]
    cfg = {"summarize_a": {"factor": 1}, "summarize_b": {"factor": 5}}
    result = _pipe(tmp_path, steps, cfg).run()
    assert {"echo_a", "echo_b", "summary_a", "summary_b"} <= set(result["artifacts"])
    assert result["artifacts"]["echo_a"].content_hash != result["artifacts"]["echo_b"].content_hash


def test_work0015_duplicate_name_or_producer_is_refused(tmp_path):
    with pytest.raises(ValueError, match="two steps named"):
        _pipe(tmp_path, [MakeData(), MakeData()])
    with pytest.raises(ValueError, match="two steps produce"):
        _pipe(tmp_path, [MakeData(), MakeData().bound(name="make_more")])


# --------------------------------------------------------------------------- C4/C5


def test_work0015_kinds_recorded_carried_on_cache_hit_and_alias(tmp_path):
    first = _pipe(tmp_path, [MakeData(), Tagged(), Alias()]).run()
    by_step = {m["step"]: m for m in first["manifests"]}
    assert by_step["tagged"]["kinds"] == {"score": "metrics"}
    assert by_step["alias"]["kinds"] == {"score_copy": "metrics"}
    assert by_step["make_data"]["kinds"] == {}
    assert first["artifacts"]["score"].meta["kind"] == "metrics"
    # upstream a cache hit, the alias recomputed: the kind survives through both
    second = _pipe(tmp_path, [MakeData(), Tagged(), Alias(note=1)]).run()
    by_step = {m["step"]: m for m in second["manifests"]}
    assert by_step["tagged"]["status"] == "cached" and by_step["tagged"]["kinds"] == {"score": "metrics"}
    assert by_step["alias"]["status"] == "success"
    assert by_step["alias"]["kinds"] == {"score_copy": "metrics"}


def test_work0015_npy_round_trip_with_a_stable_hash(tmp_path):
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    one = LocalCasStore(tmp_path / "a").save(arr, "latents", ext="npy")
    two = LocalCasStore(tmp_path / "b").save(arr.copy(), "latents", ext="npy")
    assert one.content_hash == two.content_hash and one.path.suffix == ".npy"
    back = LocalCasStore(tmp_path / "a").load(one.content_hash)
    assert back.dtype == np.float32 and np.array_equal(back, arr)
    with pytest.raises(ValueError):  # never pickled
        LocalCasStore(tmp_path / "a").save(np.array([{}], dtype=object), "x", ext="npy")


def test_work0015_set_valued_config_hashes_identically():
    assert canonical_json({"v": {"b", "a", "c"}}) == canonical_json({"v": ["a", "b", "c"]})
    assert canonical_json(frozenset({3, 1})) == "[1,3]"
    assert config_hash({"s": {"v": {"y", "x"}}}, "s") == config_hash({"s": {"v": ["x", "y"]}}, "s")


# --------------------------------------------------------------------------- C6/C7

HOST = '''
from mlpipe.compose import branch
from mlpipe.steps.demo import MakeData, Summarize

DEFAULT_CONFIG = {"make_data": {"rows": 20}, "pipeline": {"branches": ["a"]}}


def build_steps(config):
    steps = [MakeData()]
    for label in config["pipeline"]["branches"]:
        steps += branch([Summarize()], label)
    return steps
'''


@pytest.fixture
def host_cwd(tmp_path, monkeypatch):
    """A pipeline module in the working directory, nothing installed."""
    (tmp_path / "w15host").mkdir()
    (tmp_path / "w15host" / "__init__.py").write_text("")
    (tmp_path / "w15host" / "exp.py").write_text(HOST)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))  # undo the loader's insert
    yield tmp_path
    for name in [m for m in sys.modules if m.startswith("w15host")]:
        del sys.modules[name]


def test_work0015_module_path_pipeline_from_the_cwd(host_cwd):
    result = CliRunner().invoke(app, ["run", "--pipeline", "w15host.exp"])
    assert result.exit_code == 0, result.output
    assert "summarize_a" in result.output
    assert (host_cwd / "manifests" / "w15host.exp" / "index.jsonl").exists()  # name as given
    missing = CliRunner().invoke(app, ["run", "--pipeline", "w15host.nope"])
    assert missing.exit_code == 2 and "dotted" in missing.output


def test_work0015_build_steps_shaped_by_set(host_cwd):
    result = CliRunner().invoke(app, ["run", "--pipeline", "w15host.exp",
                                      "--set", 'pipeline.branches=["a","b"]'])
    assert result.exit_code == 0, result.output
    assert "summarize_a" in result.output and "summarize_b" in result.output
    shown = CliRunner().invoke(app, ["show", "--pipeline", "w15host.exp"])
    assert shown.exit_code == 0, shown.output  # show builds through the same loader


def test_work0015_set_tracker_takes_effect(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_make_tracker", lambda top, name: seen.append(top.tracker.kind))
    result = _invoke(tmp_path, "run", "--pipeline", "demo", "--set", "tracker.kind=mlflow")
    assert result.exit_code == 0, result.output
    assert seen == ["mlflow"]


def test_work0015_tune_rejects_a_pipeline_space_key(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"tune": {
        "study": "s", "storage": f"sqlite:///{tmp_path}/o.db", "metric": "total",
        "step": "summarize", "space": {"pipeline.k": {"type": "int", "low": 1, "high": 2}},
    }}))
    result = _invoke(tmp_path, "tune", "--pipeline", "demo", "--config", str(config))
    assert result.exit_code == 2 and "pipeline structure" in result.output


# --------------------------------------------------------------------------- C8


def _record(step="s", sig="x"):
    return {"step": step, "signature": sig, "status": "success", "outputs": {}, "inputs": {}}


def test_work0015_torn_index_line_is_skipped_with_a_warning(tmp_path):
    log = ManifestLog(tmp_path)
    log.write(_record(sig="a"))
    with log.index.open("a") as f:
        f.write('{"step": "torn", "sig\n')
    log.write(_record(sig="b"))
    with pytest.warns(UserWarning, match="unparsable"):
        assert [m["signature"] for m in log.entries()] == ["a", "b"]
    assert log.find_cached("b") is not None


def test_work0015_unterminated_last_line_is_left_for_later(tmp_path):
    log = ManifestLog(tmp_path)
    log.write(_record(sig="a"))
    with log.index.open("a") as f:
        f.write('{"step": "s", "signature": "late", ')
    assert [m["signature"] for m in log.entries()] == ["a"]  # half a record: not consumed
    with log.index.open("a") as f:
        f.write('"status": "success", "outputs": {}, "inputs": {}}\n')
    assert [m["signature"] for m in log.entries()] == ["a", "late"]


def test_work0015_incremental_entries_see_another_writer(tmp_path):
    reader, writer = ManifestLog(tmp_path), ManifestLog(tmp_path)
    assert reader.entries() == []
    writer.write(_record(sig="a"))
    assert [m["signature"] for m in reader.entries()] == ["a"]
    writer.write(_record(sig="b"))
    assert [m["signature"] for m in reader.entries()] == ["a", "b"]
    # replaced (a rewrite via rename) and truncated files are read from the start
    tmp = tmp_path / "new.jsonl"
    tmp.write_text(canonical_json(_record(sig="c")) + "\n")
    os.replace(tmp, reader.index)
    assert [m["signature"] for m in reader.entries()] == ["c"]
    reader.index.write_text("")
    assert reader.entries() == []


# --------------------------------------------------------------------------- C9


class Boom:
    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise RuntimeError(f"{name} is down")
        return fail


def test_work0015_raising_tracker_neither_aborts_nor_drops_manifests(tmp_path):
    with pytest.warns(UserWarning, match="tracker"):
        result = _pipe(tmp_path, [MakeData(), Summarize()], tracker=Boom()).run()
    assert _status(result) == {"make_data": "success", "summarize": "success"}
    assert len(list((tmp_path / "manifests").glob("summarize_*.json"))) == 1
    with pytest.warns(UserWarning, match="log_cached"):  # the cache-hit path too
        again = _pipe(tmp_path, [MakeData(), Summarize()], tracker=Boom()).run()
    assert set(_status(again).values()) == {"cached"}


class Interrupted(Step):
    name = "interrupted"
    inputs = ["raw_table"]
    outputs = ["never"]

    def run(self, ctx):
        raise KeyboardInterrupt


def test_work0015_ctrl_c_leaves_a_failed_manifest(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        _pipe(tmp_path, [MakeData(), Interrupted()]).run()
    last = ManifestLog(tmp_path / "manifests").entries()[-1]
    assert last["step"] == "interrupted" and last["status"] == "failed"
    assert last["error"].startswith("KeyboardInterrupt")


def test_work0015_unknown_or_reversed_from_to(tmp_path):
    pipe = _pipe(tmp_path, [MakeData(), Summarize()])
    with pytest.raises(ValueError, match="'nope' is not a step"):
        pipe.span("nope")
    with pytest.raises(ValueError, match="--to 'nope'"):
        pipe.span(None, "nope")
    with pytest.raises(ValueError, match="comes after"):
        pipe.run(from_step="summarize", to_step="make_data")
    for flags in (["--from", "nope"], ["--from", "summarize", "--to", "make_data"]):
        result = _invoke(tmp_path, "run", "--pipeline", "demo", *flags)
        assert result.exit_code == 2, result.output
    assert not (tmp_path / "manifests" / "index.jsonl").exists()  # nothing ran


def test_work0015_set_without_equals_or_through_a_value(tmp_path):
    with pytest.raises(ValueError, match="key.path=value"):
        apply_overrides({}, ["summarize.factor"])
    with pytest.raises(ValueError, match="not a mapping"):
        apply_overrides({"a": 1}, ["a.b=2"])
    result = _invoke(tmp_path, "run", "--pipeline", "demo", "--set", "summarize.factor")
    assert result.exit_code == 2 and "key.path=value" in result.output


def test_work0015_gc_reads_a_timezone_less_timestamp_as_utc(tmp_path):
    log = ManifestLog(tmp_path / "manifests" / "p")
    naive = (datetime.now(UTC) - timedelta(days=1)).replace(tzinfo=None).isoformat()
    log.write(_record() | {"outputs": {"t": "a" * 64}, "started_at": naive, "ended_at": naive})
    report = collect(tmp_path / "store", tmp_path / "manifests", tmp_path / "b.yaml", keep_days=30)
    assert report.window_manifests == 1  # recent: read as UTC, not a TypeError


def test_work0015_baselines_write_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "baselines.yaml"
    baselines.write_pin(path, "p", "champion", {"bundle_hash": "a" * 64})
    before = path.read_text()

    def crash(self, target):
        raise OSError("disk gone")

    monkeypatch.setattr(Path, "replace", crash)
    with pytest.raises(OSError):
        baselines.write_pin(path, "p", "champion", {"bundle_hash": "b" * 64})
    assert path.read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == ["baselines.yaml"]  # no temp left


class Configured(Step):
    """Config under its bound name: a branch reads its own subtree."""

    name = "configured"
    inputs: list[str] = []
    outputs = ["value"]

    class Config(StrictConfig):
        v: int = 0

    config_model = Config

    def run(self, ctx):
        v = self.Config.model_validate(ctx.config.get(self.name, {})).v
        return StepResult(outputs={"value": ctx.put({"v": v}, "value", ext="json")})


def test_work0015_bound_name_validates_its_own_subtree(tmp_path):
    step = Configured().bound("c2", {"value": "value2"})
    with pytest.raises(Exception, match="extra"):
        _pipe(tmp_path, [step], {"c2": {"w": 1}}).run()
    result = _pipe(tmp_path, [step], {"c2": {"v": 7}}).run()
    assert LocalCasStore(tmp_path / "store").load(result["artifacts"]["value2"].content_hash) == {"v": 7}


def test_work0015_function_param_body_edit_moves_code_hash(tmp_path, monkeypatch):
    """A function handed to a constructor is hashed by source, not only by name."""
    import importlib
    import sys

    from mlpipe.core.signature import code_hash

    pkg = tmp_path / "hookpkg0015"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "hooks.py").write_text("def shape(x):\n    return x\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    hooks = importlib.import_module("hookpkg0015.hooks")

    class Shaped(Step):
        name, inputs, outputs = "shaped", [], ["out"]

        def __init__(self, fn):
            self.fn = fn

        def run(self, ctx):
            raise NotImplementedError

    nested = ([hooks.shape], {"fns": {"a": hooks.shape}}, (1, [hooks.shape]))
    before = [code_hash(Shaped(fn)) for fn in (hooks.shape, *nested)]
    (pkg / "hooks.py").write_text("def shape(x):\n    return x * 2\n")
    after = [code_hash(Shaped(fn)) for fn in (hooks.shape, *nested)]
    # a function inside a list or dict param is named in the signature: its body counts too
    assert all(b != a for b, a in zip(before, after, strict=True))
    sys.modules.pop("hookpkg0015.hooks", None)
    sys.modules.pop("hookpkg0015", None)


def test_work0015_unbuilt_branch_defaults_are_not_typos(tmp_path):
    """A config-shaped pipeline's DEFAULT_CONFIG names steps it may not build."""
    args = ["--pipeline", "demo-branches", "--store-dir", str(tmp_path / "store"),
            "--manifests-dir", str(tmp_path / "manifests")]
    one = CliRunner().invoke(app, ["run", *args, "--set", 'pipeline.branches=["plain"]'])
    assert one.exit_code == 0, one.output
    assert "train_plain" in one.output and "train_clustered" not in one.output
    typo = CliRunner().invoke(app, ["run", *args, "--set", "train_plian.target=spend"])
    assert typo.exit_code != 0


# --------------------------------------------------------------------------- review fixes


class Held(Step):
    """A host step holding a path (a setting) and a client (state, not behaviour)."""

    name, inputs, outputs = "held", [], ["out"]

    def __init__(self, root, client=None) -> None:
        self.root = root
        self._client = client

    def run(self, ctx):
        return StepResult(outputs={"out": ctx.put({"root": str(self.root)}, "out", ext="json")})


def test_work0015_private_attributes_skipped_and_paths_render_as_text():
    sig = step_signature(Held(Path("data/raw")), {}, {})
    assert Held(Path("data/raw")).params() == {"root": Path("data/raw")}
    assert step_signature(Held(Path("data/raw"), client=object()), {}, {}) == sig
    assert step_signature(Held("data/raw"), {}, {}) == sig  # the path's text is the setting
    assert step_signature(Held(Path("data/other")), {}, {}) != sig
    assert step_signature(Held([Path("a"), {"b": Path("c")}]), {}, {})  # nested too
    with pytest.raises(TypeError, match="held.root"):
        step_signature(Held(object()), {}, {})


def test_work0015_torn_line_without_newline_does_not_swallow_the_next(tmp_path):
    log = ManifestLog(tmp_path)
    log.write(_record(sig="a"))
    assert [m["signature"] for m in log.entries()] == ["a"]
    with log.index.open("a") as f:
        f.write('{"step": "torn", "sig')  # killed mid-line: no newline
    log.write(_record(sig="b"))
    for reader in (log, ManifestLog(tmp_path)):  # the same instance and a fresh one
        with pytest.warns(UserWarning, match="unparsable"):
            assert [m["signature"] for m in reader.entries()][-1] == "b"
        assert reader.find_cached("b") is not None


def test_work0015_manifest_records_params_bind_and_pipeline(tmp_path):
    config = {"pipeline": {"k": 2}}
    steps = [MakeData(), Scale(3).bound("scale3", {"raw_table": "raw_table", "scaled": "s3"})]
    first = _pipe(tmp_path, steps, config).run()
    again = _pipe(tmp_path, steps, config).run()
    for result, status in ((first, "success"), (again, "cached")):
        by_step = {m["step"]: m for m in result["manifests"]}
        assert by_step["scale3"]["status"] == status
        assert by_step["scale3"]["params"] == {"factor": 3}
        assert by_step["scale3"]["bind"] == {"raw_table": "raw_table", "scaled": "s3"}
        assert by_step["scale3"]["pipeline"] == {"k": 2}
        assert (by_step["make_data"]["params"], by_step["make_data"]["bind"]) == ({}, {})
    plain = _pipe(tmp_path / "p", [MakeData()]).run()["manifests"][0]
    assert plain["pipeline"] == {}


def test_work0015_module_path_does_not_put_the_cwd_first(host_cwd):
    sys.path[:] = [p for p in sys.path if p not in ("", ".", str(host_cwd))]
    result = CliRunner().invoke(app, ["run", "--pipeline", "w15host.exp"])
    assert result.exit_code == 0, result.output
    assert sys.path[-1] == str(host_cwd) and sys.path[0] != str(host_cwd)


def test_work0015_branch_refuses_a_read_before_its_producer():
    with pytest.raises(ValueError, match=r"'summarize' reads 'raw_table'.*'make_data'"):
        branch([Summarize(), MakeData()], "a")
    assert [s.name for s in branch([MakeData(), Summarize()], "a")] == ["make_data_a", "summarize_a"]
