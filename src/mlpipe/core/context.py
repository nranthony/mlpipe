"""RunContext implementation — the only door a Step has to the outside world —
plus the NoopTracker satisfying the Tracker port until MLflow arrives (cycle 7).
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import polars as pl

from mlpipe.core import interfaces
from mlpipe.core.interfaces import Artifact


def call_tracker(tracker: Any, method: str, *args: Any, **kwargs: Any) -> Any:
    """The tracker is a view (losing it loses no provenance), so its failure must
    never abort a run or cost the manifest: warn and carry on."""
    try:
        return getattr(tracker, method)(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 — any tracker fault, by design
        warnings.warn(f"tracker {method} failed, run continues: {type(exc).__name__}: {exc}",
                      stacklevel=2)
        return None


class NoopTracker:
    def start_run(self, manifest: dict[str, Any]) -> str:
        return "noop"

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        pass

    def register_model(self, artifact: Artifact, name: str) -> str | None:
        return None

    def set_alias(self, name: str, alias: str, version: str) -> None:
        pass

    def end_run(self, status: str) -> None:
        pass

    def log_curve(self, name: str, values: list[float]) -> None:
        pass

    def log_artifact(self, artifact: Artifact) -> None:
        pass

    def start_pipeline(self, run_id: str, tag: str | None) -> None:
        pass

    def end_pipeline(self, status: str) -> None:
        pass

    def log_cached(self, manifest: dict[str, Any]) -> None:
        pass


class RunContext(interfaces.RunContext):
    """Implements the port; the pipeline reads the per-step bookkeeping."""

    def __init__(self, config: Any, store: Any, tracker: Any) -> None:
        super().__init__(config, store, tracker)
        self.registry: dict[str, Artifact] = {}  # this run's artifacts, by key
        self.manifest_log: Any = None  # set by Pipeline; enables previous()
        self.reset_step()

    def reset_step(self, declared: list[str] | None = None,
                   key_map: dict[str, str] | None = None) -> None:
        # Steps speak their own logical keys; the registry and manifests hold the
        # actual ones, so one step class can run twice in a pipeline (ADR-0011).
        self._keys = dict(key_map or {})
        self._declared = set(declared or ())  # the running step's `inputs`, logical
        self.step_inputs: dict[str, str] = {}  # by actual key
        self.step_outputs: dict[str, Artifact] = {}  # by actual key
        self.step_metrics: dict[str, float] = {}
        self.step_meta: dict[str, Any] = {}

    def log_meta(self, key: str, value: Any) -> None:
        """Non-numeric facts destined for the manifest (dataset name, sizes...)."""
        self.step_meta[key] = value

    def register(self, artifact: Artifact) -> None:
        self.registry[artifact.key] = artifact

    def actual(self, key: str) -> str:
        return self._keys.get(key, key)

    def input_hashes(self, keys: list[str]) -> dict[str, str]:
        missing = [self.actual(k) for k in keys if self.actual(k) not in self.registry]
        if missing:
            raise KeyError(f"inputs not available: {missing}")
        return {k: self.registry[self.actual(k)].content_hash for k in keys}

    def _input(self, key: str) -> Artifact:
        """Only declared inputs enter the signature, so only they may be read:
        anything else would make a stale cache hit look valid."""
        if key not in self._declared:
            raise KeyError(f"undeclared input {key!r}: list it in the step's `inputs`")
        artifact = self.registry[self.actual(key)]
        self.step_inputs[artifact.key] = artifact.content_hash
        return artifact

    def get(self, key: str) -> Any:
        return self._store.load(self._input(key).content_hash)

    def get_lazy(self, key: str) -> pl.LazyFrame:
        """Streaming access to a parquet artifact — for steps that must not
        materialize multi-GB tables (e.g. validation scans)."""
        return pl.scan_parquet(self._input(key).path)

    def put(self, obj: Any, key: str, *, ext: str = "parquet", kind: str | None = None) -> Artifact:
        artifact = self._store.save(obj, self.actual(key), ext=ext)
        if kind:
            artifact = dataclasses.replace(artifact, meta={**artifact.meta, "kind": kind})
        return self._output(artifact)

    def put_alias(self, key: str, source_key: str) -> Artifact:
        """Pass-through output: new key, same content hash and kind, no new bytes."""
        src = self._input(source_key)
        return self._output(dataclasses.replace(src, key=self.actual(key)))

    def _output(self, artifact: Artifact) -> Artifact:
        self.step_outputs[artifact.key] = artifact
        self.register(artifact)
        return artifact

    def previous(self, step_name: str) -> dict | None:
        """Latest completed manifest for a step — e.g. row counts of the
        previous snapshot. None on the first ever run."""
        if self.manifest_log is None:
            return None
        for m in reversed(self.manifest_log.entries()):
            if m["step"] == step_name and m["status"] in ("success", "cached"):
                return m
        return None

    def log_metric(self, name: str, value: float) -> None:
        self.step_metrics[name] = float(value)
        call_tracker(self._tracker, "log_metrics", {name: float(value)})

    def log_curve(self, name: str, values: list[float]) -> None:
        if hasattr(self._tracker, "log_curve"):
            call_tracker(self._tracker, "log_curve", name, [float(v) for v in values])
        else:  # a host tracker predating ADR-0010
            for i, v in enumerate(values):
                call_tracker(self._tracker, "log_metrics", {name: float(v)}, step=i)
