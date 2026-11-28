"""Authoritative ports for mlpipe. Cycle 0 implements against these.

Design rules (see DESIGN.md §3):
- Steps talk only to RunContext.
- Port signatures mention only our types: polars, numpy, Path, and the small
  dataclasses below. No torch/lightgbm/mlflow types may appear here.
- Keep this file dependency-light: stdlib + polars + numpy only.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import polars as pl

# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Artifact:
    """A persisted, immutable, content-addressed output."""

    key: str                 # registry (actual) key, e.g. "clean_table"
    content_hash: str        # sha256 of serialized bytes
    path: Path               # store/<hash[:2]>/<hash>.<ext>
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FoldPlan:
    """Grouped CV plan. An artifact in its own right — comparisons must cite the
    same plan hash. Domain semantics (time order, purge, embargo) belong to the step
    that builds the plan and travel in `meta`; consumers read only folds."""

    folds: list[tuple[np.ndarray, np.ndarray]]  # (train_idx, valid_idx)
    plan_hash: str
    group_column: str | None = None  # rows sharing a group never straddle a split
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class StepResult:
    outputs: dict[str, Artifact]
    metrics: dict[str, float] = field(default_factory=dict)
    status: str = "success"


# --------------------------------------------------------------------------- ports


@runtime_checkable
class ArtifactStore(Protocol):
    def save(self, obj: Any, key: str, *, ext: str) -> Artifact: ...
    def load(self, content_hash: str) -> Any: ...
    def exists(self, content_hash: str) -> bool: ...


@runtime_checkable
class Tracker(Protocol):
    """Thin view over our manifests. No provenance logic lives here — losing the
    tracker must lose zero provenance."""

    def start_run(self, manifest: dict[str, Any]) -> str: ...
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...
    def register_model(self, artifact: Artifact, name: str) -> str | None: ...
    def set_alias(self, name: str, alias: str, version: str) -> None: ...
    def end_run(self, status: str) -> None: ...
    # Views only (ADR-0010): the store holds the canonical copy of both. Trackers
    # predating them may omit them; the pipeline and RunContext then fall back.
    def log_curve(self, name: str, values: list[float]) -> None: ...
    def log_artifact(self, artifact: Artifact) -> None: ...
    # Grouping, also optional: a parent run per pipeline run (`run_id` as in the
    # manifests), and a cache hit's manifest, so the view shows every step.
    def start_pipeline(self, run_id: str, tag: str | None) -> None: ...
    def end_pipeline(self, status: str) -> None: ...
    def log_cached(self, manifest: dict[str, Any]) -> None: ...


@runtime_checkable
class ModelBackend(Protocol):
    """SageMaker-Estimator-equivalent. One adapter per model family. No save/load:
    the train step stores the fitted backend object itself (joblib, via the
    store), so an adapter must be picklable and needs no persistence code."""

    def fit(
        self,
        X: pl.DataFrame,
        y: np.ndarray,
        params: dict[str, Any],
    ) -> None: ...
    def predict(self, X: pl.DataFrame) -> np.ndarray: ...


@runtime_checkable
class CurveBackend(ModelBackend, Protocol):
    """Optional richer port (ADR-0010). A backend with `history` also accepts an
    eval set in `fit`; the train step passes each fold's validation rows and
    stores the per-iteration history and the importances as artifacts."""

    def fit(
        self,
        X: pl.DataFrame,
        y: np.ndarray,
        params: dict[str, Any],
        eval_set: tuple[pl.DataFrame, np.ndarray] | None = None,
    ) -> None: ...
    def history(self) -> dict[str, list[float]]: ...  # "<split>_<metric>" -> per iteration
    def feature_importance(self) -> dict[str, float] | None: ...


# --------------------------------------------------------------------------- core


class RunContext(ABC):
    """The only door a Step has to the outside world. This class declares the
    whole step-facing surface: `config` plus the methods below. Steps may use
    nothing else (tests/test_work0006_phase2.py enforces it); the pipeline's
    bookkeeping lives on the implementation in `mlpipe.core.context`."""

    def __init__(self, config: Any, store: ArtifactStore, tracker: Tracker) -> None:
        self.config = config  # the full, validated config; steps read their own subtree
        self._store = store
        self._tracker = tracker

    # inputs: only keys in the running step's `inputs` (they alone are hashed).
    # Every key here is the step's own logical key; the context maps it through
    # the step's `key_map` to the registry key (ADR-0011).
    @abstractmethod
    def get(self, key: str) -> Any:
        """Load a declared input artifact into memory."""

    @abstractmethod
    def get_lazy(self, key: str) -> pl.LazyFrame:
        """Scan a declared parquet input without materializing it."""

    @abstractmethod
    def input_hashes(self, keys: list[str]) -> dict[str, str]:
        """Content hashes of available artifacts, by key."""

    @abstractmethod
    def previous(self, step_name: str) -> dict[str, Any] | None:
        """Latest completed manifest for a step, or None on the first run."""

    # outputs
    @abstractmethod
    def put(self, obj: Any, key: str, *, ext: str = "parquet", kind: str | None = None) -> Artifact:
        """Persist an output artifact in the store. `kind` (advisory, see
        `mlpipe.kinds`) tells views what shape it has (ADR-0012)."""

    @abstractmethod
    def put_alias(self, key: str, source_key: str) -> Artifact:
        """Re-emit a declared input under a new key, with no new bytes (and its kind)."""

    # records
    @abstractmethod
    def log_metric(self, name: str, value: float) -> None:
        """Numeric metric: into the manifest and to the tracker."""

    @abstractmethod
    def log_curve(self, name: str, values: list[float]) -> None:
        """Per-iteration series, to the tracker only: the step also puts it as an
        artifact, which is the record (ADR-0010)."""

    @abstractmethod
    def log_meta(self, key: str, value: Any) -> None:
        """Non-numeric fact for the manifest."""


class Step(ABC):
    """A pure function from named input artifacts to named output artifacts."""

    name: str
    inputs: list[str]
    outputs: list[str]
    # Extra module prefixes whose source counts as this step's behaviour, beyond
    # mlpipe's steps/backends and the step's own top-level package: e.g.
    # ("shrec.",) for a sibling library a feature step calls. Data files never
    # reach a signature this way; pass them as seeded artifacts or config values.
    code_roots: tuple[str, ...] = ()
    # Logical key -> registry key, set only by `bound` (ADR-0011). Replaced, never
    # mutated: the class default is shared by every instance.
    key_map: dict[str, str] = {}

    def bound(self, name: str | None = None, keys: dict[str, str] | None = None) -> Step:
        """A copy under another name (so another config subtree) and/or reading
        and writing other registry keys; the step's code keeps its own keys."""
        unknown = set(keys or {}) - {*self.inputs, *self.outputs}
        if unknown:
            raise KeyError(f"step {self.name!r} has no input or output {sorted(unknown)}")
        step = copy.copy(self)
        if name is not None:
            step.name = name
        if keys:
            step.key_map = {**self.key_map, **keys}
        return step

    def actual(self, key: str) -> str:
        return self.key_map.get(key, key)

    def params(self) -> dict[str, Any]:
        """Constructor state, which changes behaviour as surely as code does, so it
        is in the signature. Name and keys are hashed on their own.

        An attribute whose name starts with `_` is left out: state that is not
        behaviour (a client, a cache, a handle) goes in a private attribute. A
        `pathlib.Path` enters as its string; anything else that cannot be rendered
        faithfully raises when the signature is computed."""
        return {k: v for k, v in vars(self).items()
                if k not in ("name", "key_map") and not k.startswith("_") and v is not None}

    def code_deps(self, cfg: dict[str, Any]) -> list[str]:
        """Module names this step resolves at runtime rather than importing, e.g.
        a model backend chosen by config. Statically imported modules are found
        automatically; override only for lazy lookups the parser cannot see."""
        return []

    def signature(self, ctx: RunContext) -> str:
        """hash(step name, code version, resolved config subtree, input hashes,
        params, key map). Concrete steps normally do not override."""
        from mlpipe.core.signature import step_signature

        return step_signature(self, ctx.input_hashes(self.inputs), ctx.config)

    @abstractmethod
    def run(self, ctx: RunContext) -> StepResult: ...
