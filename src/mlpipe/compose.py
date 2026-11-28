"""Composing pipelines from bound steps (ADR-0011).

    steps = [ingest, features, cvplan,
             *branch([TrainStep(), TabularEvalStep()], "a"),   # train_a -> model_a, ...
             *branch([TrainStep(), TabularEvalStep()], "b")]   # same code, own config

Each copy runs under its own name (so its own config subtree and cache entry)
and writes its own keys, so two branches of one step class sit in one pipeline.
"""

from __future__ import annotations

from collections.abc import Iterable

from mlpipe.core.interfaces import Step


def _check_order(steps: list[Step]) -> None:
    """A step reading what a later step in the list writes would be renamed to read
    a key nothing has produced yet: say so now, not as a KeyError mid-run."""
    for i, step in enumerate(steps):
        for later in steps[i + 1:]:
            produced = {later.actual(k) for k in later.outputs}
            for key in step.inputs:
                if step.actual(key) in produced:
                    raise ValueError(
                        f"branch: step {step.name!r} reads {step.actual(key)!r}, which the later "
                        f"step {later.name!r} produces; put {later.name!r} first")


def branch(steps: list[Step], label: str, shared: Iterable[str] = ()) -> list[Step]:
    """`steps` renamed `<name>_<label>`. Every key produced inside the list, other
    than those in `shared`, becomes `<key>_<label>`, and the list's own reads of
    it follow; keys produced outside the list (the common upstream) are untouched."""
    _check_order(steps)
    own = {s.actual(k) for s in steps for k in s.outputs} - set(shared)
    return [
        s.bound(
            name=f"{s.name}_{label}",
            keys={k: f"{s.actual(k)}_{label}" for k in (*s.inputs, *s.outputs) if s.actual(k) in own},
        )
        for s in steps
    ]
