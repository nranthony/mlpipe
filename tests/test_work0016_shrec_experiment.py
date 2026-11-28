"""work/0016 X1: the host-style shrec experiment (`experiments/shrec_drivers.py`).

The pipeline's shape is checked everywhere; running it needs shrec, which mlpipe does
not depend on, so those tests skip where it is not importable.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mlpipe.cli import app

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = "experiments.shrec_drivers"
SMALL = ["--set", "make.length=300", "--set", "make.per_driver=3"]


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Run data in a temp dir, the repo's `experiments` package importable."""
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_work0016_shrec_pipeline_shape_follows_arms(project):
    from experiments import shrec_drivers as mod

    names = [s.name for s in mod.build_steps(mod.DEFAULT_CONFIG)]
    assert names[:2] == ["make", "drivers"]
    assert {"associate_recurrence", "consensus_drivers", "agreement_raw"} <= set(names)
    # the raw arm alone needs no per-series shrec step
    raw_only = [s.name for s in mod.build_steps({"pipeline": {"arms": ["raw"]}})]
    assert raw_only == ["make", "associate_raw", "consensus_raw", "agreement_raw"]
    with pytest.raises(ValueError):
        mod.build_steps({"pipeline": {"arms": ["raw", "raw"]}})


def test_work0016_shrec_describe_needs_no_shrec(project):
    result = CliRunner().invoke(app, ["describe", "--pipeline", PIPELINE])
    assert result.exit_code == 0, result.output
    assert "recurrence_similarity" in result.output


def test_work0016_shrec_recurrence_arm_recovers_the_driver_groups(project):
    pytest.importorskip("shrec")
    runner = CliRunner()
    first = runner.invoke(app, ["run", "--pipeline", PIPELINE, "--tag", "t", "--json", *SMALL])
    assert first.exit_code == 0, first.output
    again = runner.invoke(app, ["run", "--pipeline", PIPELINE, "--tag", "again", *SMALL])
    assert again.exit_code == 0, again.output
    assert "(0 success, 11 cached)" in again.output

    compared = runner.invoke(app, ["compare", "--pipeline", PIPELINE, "--runs", "t", "--json"])
    assert compared.exit_code == 0, compared.output
    result = json.loads(compared.output)
    # unsupervised arms: shown side by side, never ranked
    assert result["mode"] == "arms" and result["verdict"]["status"] == "not comparable"
    assert "best" not in result
    metrics = result["metrics"]
    # well-separated drivers: the recurrence grouping is exact on this seed
    assert metrics["agreement_recurrence"]["ari"] == pytest.approx(1.0)
    # the cluster drivers themselves are only weakly recovered at this size (short
    # series, three members per cluster): reported, not asserted to be good
    assert 0.0 <= metrics["agreement_recurrence"]["driver_rho_mean"] <= 1.0
