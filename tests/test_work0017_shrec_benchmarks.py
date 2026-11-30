"""The host-style experiment on shrec's own benchmark measurements
(`experiments/shrec_benchmarks.py`). Its shape is checked everywhere; running it needs
shrec importable and its benchmark data on disk, so those tests skip otherwise."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from mlpipe.cli import app

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = "experiments.shrec_benchmarks"
DATA = Path("/workspace/shrec/benchmarks/data")


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_shrec_benchmarks_shape_follows_the_task(project):
    from experiments import shrec_benchmarks as mod

    names = [s.name for s in mod.build_steps(mod.DEFAULT_CONFIG)]
    assert names == ["load", "reconstruct_shrec", "agreement_shrec", "reconstruct_pca",
                     "agreement_pca", "reconstruct_mean", "agreement_mean"]
    group = [s.name for s in mod.build_steps({"pipeline": {"task": "group", "arms": ["raw"]}})]
    assert group == ["load", "associate_raw", "consensus_raw", "agreement_raw"]
    with pytest.raises(ValueError):
        mod.ReconstructStep("nope")
    assert set(mod.SHA256) >= {f"{d}_{w}.npy" for d in mod.DATASETS for w in ("data", "driver")}


def test_shrec_benchmarks_refuses_a_file_that_is_not_the_pinned_one(project):
    from experiments import shrec_benchmarks as mod

    (project / "ecg_data.npy").write_bytes(b"not the benchmark")
    cfg = mod.LoadConfig(data_dir=str(project))
    with pytest.raises(ValueError, match="is not the pinned"):
        mod.read_array(cfg, "ecg", "data")
    with pytest.raises(FileNotFoundError):
        mod.read_array(cfg, "eco", "data")
    with pytest.raises(ValueError, match="no pinned file"):
        mod.read_array(mod.LoadConfig(split="val"), "lorenz", "data")
    assert mod.pick(10, None).tolist() == list(range(10))
    assert mod.pick(10, 3).tolist() == [0, 4, 9]
    assert np.all(np.diff(mod.pick(96, 8)) > 0)


def test_shrec_benchmarks_eco_runs_and_caches(project):
    pytest.importorskip("shrec")
    if not (DATA / "eco_data.npy").is_file():
        pytest.skip("shrec benchmark data is not on this machine")
    runner = CliRunner()
    args = ["run", "--pipeline", PIPELINE, "--set", "load.dataset=eco"]
    first = runner.invoke(app, [*args, "--tag", "eco"])
    assert first.exit_code == 0, first.output
    again = runner.invoke(app, [*args, "--tag", "eco-again"])
    assert "(0 success, 7 cached)" in again.output

    compared = runner.invoke(app, ["compare", "--pipeline", PIPELINE, "--runs", "eco", "--json"])
    result = json.loads(compared.output)
    assert result["mode"] == "arms" and "best" not in result  # unsupervised: never ranked
    for arm in ("agreement_shrec", "agreement_pca", "agreement_mean"):
        rho = result["metrics"][arm]["driver_rho"]
        assert 0.0 <= rho <= 1.0 and result["metrics"][arm]["n"] == 374
