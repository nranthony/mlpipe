"""Entry-point discovery: host packages register pipelines and model backends
without mlpipe knowing their names (stdlib `importlib.metadata`).

    [project.entry-points."mlpipe.pipelines"]
    myproj = "myproj.pipeline"             # module with build_steps() and DEFAULT_CONFIG

    [project.entry-points."mlpipe.backends"]
    xgboost = "myproj.backends:XGBBackend"  # a ModelBackend class

A pipeline module may also define `build_serve_steps() -> list[Step]` (ADR-0007),
run by `mlpipe predict` with the pinned bundle seeded. Its first step is the
source (no inputs, exactly one output; what it reads is named in its config, e.g.
a round), its last a `mlpipe.steps.predict.PredictStep` (a host's feature fill
goes in as `PredictStep(prepare=...)`). Both lists share DEFAULT_CONFIG. `run`
and `tune` call it for step names too, so it must import cheaply (heavy clients
imported inside functions). Without it, predict scores `--input` with
`PredictStep()`. The old `serve_input` and `prepare` hooks are rejected.

Entry points live in installed package metadata, so a new one appears only after
the host package is (re)installed. mlpipe's own pipelines and backends are
builtins here, which keeps them working in an environment synced before this
existed.
"""

from __future__ import annotations

import importlib
import os
import sys
from importlib.metadata import entry_points
from types import ModuleType

PIPELINES = "mlpipe.pipelines"
BACKENDS = "mlpipe.backends"

BUILTIN_PIPELINES = {
    "demo": "mlpipe.steps.demo",
    "demo-tabular": "mlpipe.steps.demo_tabular",
    "demo-branches": "mlpipe.steps.demo_branches",
    "demo-series": "mlpipe.steps.demo_series",
    "demo-graph": "mlpipe.steps.demo_graph",
    # "-example": a host's own Numerai pipeline keeps the plain name (ADR-0009)
    "numerai-example": "mlpipe.examples.numerai.pipeline",
    "titanic-example": "mlpipe.examples.titanic.pipeline",
}


def registered(group: str, builtins: dict[str, str]) -> dict[str, str]:
    """name -> import target (`module` or `module:attr`): builtins plus installed
    entry points. One name claimed by two different targets is an error, never a
    silent override."""
    found = dict(builtins)
    for ep in entry_points(group=group):
        if found.setdefault(ep.name, ep.value) != ep.value:
            raise ValueError(
                f"{group}: {ep.name!r} is registered twice ({found[ep.name]} and {ep.value})"
            )
    return found


def pipeline_module(name: str) -> ModuleType:
    """A registered name, else a dotted module path importable from the working
    directory (ADR-0011): an agent can write a pipeline and run it at once,
    without installing an entry point."""
    targets = registered(PIPELINES, BUILTIN_PIPELINES)
    if name in targets:
        return importlib.import_module(targets[name])
    module = _project_module(name)
    if module is None:
        raise KeyError(
            f"unknown pipeline {name!r}; registered: {sorted(targets)}; or give a dotted "
            "module path importable from the working directory that defines build_steps "
            "(e.g. experiments.cluster_ablation)"
        )
    return module


def _project_module(name: str) -> ModuleType | None:
    if not all(part.isidentifier() for part in name.split(".")):
        return None
    # Left on sys.path: signatures locate the module's source later by find_spec.
    # Appended, not put first: a stray file in the cwd (a `polars.py`, a `lightgbm.py`)
    # must not shadow a library some step imports lazily later in the run.
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.append(cwd)
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name and (name == exc.name or name.startswith(f"{exc.name}.")):
            return None  # the module itself is absent
        raise  # it exists but imports something missing: that error is the useful one
    return module if hasattr(module, "build_steps") else None
