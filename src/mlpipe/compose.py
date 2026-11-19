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


def branch(steps: list[Step], label: str, shared: Iterable[str] = ()) -> list[Step]:
    """`steps` renamed `<name>_<label>`. Every key produced inside the list, other
    than those in `shared`, becomes `<key>_<label>`, and the list's own reads of
    it follow; keys produced outside the list (the common upstream) are untouched."""
    own = {s.actual(k) for s in steps for k in s.outputs} - set(shared)
    return [
        s.bound(
            name=f"{s.name}_{label}",
            keys={k: f"{s.actual(k)}_{label}" for k in (*s.inputs, *s.outputs) if s.actual(k) in own},
        )
        for s in steps
    ]
