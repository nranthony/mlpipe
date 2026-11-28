"""Top-level pipeline config (work/0004 B): the keys that belong to no step.

A config file holds one subtree per step (validated by that step's
`config_model`) plus the orchestrator-level keys below. Anything else at the
top level is a typo and dies here, before any step runs (DESIGN.md §5).

Top-level keys are deliberately outside every step signature, so nothing that
changes a step's output may live here. That is why there is no top-level
`seed`: a seed must sit in the subtree of the step it affects (e.g.
`train.model.params`), where it is hashed.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictConfig(BaseModel):
    """Base for every config model, top-level and per step: an unknown key is a
    typo and must fail validation, never vanish from the config and the
    signature. `Pipeline.run` refuses a step `config_model` that allows extras."""

    model_config = ConfigDict(extra="forbid")


def forbids_extras(model: type[BaseModel]) -> bool:
    return model.model_config.get("extra") == "forbid"


class TrackerConfig(StrictConfig):
    kind: Literal["none", "mlflow"] = "none"
    uri: str = "sqlite:///mlruns/mlflow.db"
    experiment: str = "mlpipe"


class IntSpace(StrictConfig):
    type: Literal["int"]
    low: int
    high: int


class FloatSpace(StrictConfig):
    type: Literal["float"]
    low: float
    high: float
    log: bool = False


class TuneConfig(StrictConfig):
    study: str
    storage: str
    metric: str  # a metric the `step` below logs, e.g. evaluate's val_r2
    direction: Literal["maximize", "minimize"] = "maximize"
    step: str = "evaluate"  # trials run up to this step and read its metrics
    n_trials: int = Field(default=5, gt=0)
    space: dict[str, Annotated[IntSpace | FloatSpace, Field(discriminator="type")]]


class PipelineConfig(StrictConfig):
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    tune: TuneConfig | None = None
    # Machine-local input cache: a location, not content, so it is outside every
    # signature by design (moving it must not bust the ingest cache).
    download_dir: str | None = None
    # Structure parameters read by `build_steps(config)` (ADR-0011): how many
    # branches, which steps. Outside every signature, so they may reach a step
    # only as its name, keys or constructor arguments, all of which are hashed.
    pipeline: dict[str, Any] = {}


def validate_config(config: dict, step_names: list[str]) -> PipelineConfig:
    """Validate the non-step keys; unknown top-level keys are rejected."""
    return PipelineConfig.model_validate(
        {k: v for k, v in config.items() if k not in step_names}
    )
