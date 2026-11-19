"""Runs and honest comparison (ADR-0013), as pure functions over manifest records.

A *run* is every record sharing a `run_id`, and its *effective record* per step is
the last completed (`success` or `cached`) one: a cache hit carries the outputs,
metrics, meta and kinds of the execution it reused, so a run reads the same
whether its steps ran or were served from cache. Records without a `run_id`
(logs older than run grouping) are left out of runs and only counted.

Metric naming rule, applied by every command: a metric keeps its plain name,
unless more than one step name logs that metric across the runs being shown, in
which case every occurrence is `<step>.<metric>`. Decided per call over the whole
set of runs, so the same metric has the same name in every column.

Comparability (AGENTS.md, ADR-0013): runs are `comparable` only if their
`plan_hash` AND `rows_hash` match and neither is None. A run's hashes come from
the step meta of its score/eval steps; when its steps disagree the run is
`mixed` and counts as not comparable. When the verdict is not `comparable`,
no function here names a best run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DONE = ("success", "cached")
ABSENT = "<absent>"  # a config key one run has and another lacks
COMPARABLE = "comparable"
UNVERIFIED = "row identity unverified"
NOT_COMPARABLE = "not comparable"


class SelectorError(ValueError):
    """A run selector that matches no run, or is ambiguous."""


@dataclass
class Run:
    run_id: str
    records: list[dict]
    position: int  # index of the run's last record in the log: newer is larger

    @property
    def tag(self) -> str | None:
        return next((r["tag"] for r in self.records if r.get("tag")), None)

    @property
    def ended_at(self) -> str:
        return max((r.get("ended_at") or "" for r in self.records), default="")

    @property
    def label(self) -> str:
        return self.run_id[:8] + (f" ({self.tag})" if self.tag else "")

    def effective(self) -> dict[str, dict]:
        """step -> its last completed record, in the order steps first appear."""
        out: dict[str, dict] = {}
        for r in self.records:
            if r["status"] in DONE:
                out.pop(r["step"], None)
                out[r["step"]] = r
        return out

    def counts(self) -> dict[str, int]:
        steps = self.effective()
        return {"success": sum(r["status"] == "success" for r in steps.values()),
                "cached": sum(r["status"] == "cached" for r in steps.values()),
                "failed": sum(r["status"] == "failed" for r in self.records)}


def group_runs(entries: list[dict]) -> tuple[list[Run], int]:
    """(runs oldest first, number of records skipped for lacking a run_id).
    `promote` records are not runs of a pipeline and are skipped too."""
    by_id: dict[str, list[dict]] = {}
    last: dict[str, int] = {}
    legacy = 0
    for i, r in enumerate(entries):
        if r.get("status") == "promoted":
            continue
        if not r.get("run_id"):
            legacy += 1
            continue
        by_id.setdefault(r["run_id"], []).append(r)
        last[r["run_id"]] = i
    runs = [Run(rid, recs, last[rid]) for rid, recs in by_id.items()]
    return sorted(runs, key=lambda r: r.position), legacy


def resolve(runs: list[Run], selector: str) -> tuple[Run, str | None]:
    """The run a selector names, and a note when the choice was not unique. An
    exact tag wins (a tag like `bad` or `a` is also a valid hex prefix, and the
    tag is the deliberate one); a tag on several runs takes the newest and says
    so. Otherwise the selector is a `run_id` prefix, and an ambiguous prefix is an
    error."""
    if not selector:
        raise SelectorError("empty run selector")
    by_tag = [r for r in runs if r.tag == selector]
    if by_tag:
        newest = max(by_tag, key=lambda r: r.position)
        notes = []
        if len(by_tag) > 1:
            notes.append(f"tag {selector!r} matches {len(by_tag)} runs; using the newest, "
                         f"{newest.run_id[:8]}")
        if any(r.run_id.startswith(selector) for r in runs):
            notes.append(f"{selector!r} is also a run_id prefix; the tag was used")
        return newest, "; ".join(notes) or None
    by_prefix = [r for r in runs if r.run_id.startswith(selector)]
    if len(by_prefix) > 1:
        raise SelectorError(f"{selector!r} is ambiguous: matches run_id "
                            f"{[r.run_id[:12] for r in by_prefix]}; use a longer prefix")
    if by_prefix:
        return by_prefix[0], None
    known = [r.run_id[:8] for r in runs[-5:]]
    raise SelectorError(f"{selector!r} is neither a run_id prefix nor a tag (newest runs: {known})")


# ------------------------------------------------------------------ metrics, hashes


def run_metrics(runs: list[Run]) -> dict[str, dict[str, float]]:
    """run_id -> metrics, named by the module's rule."""
    steps_logging: dict[str, set[str]] = {}
    for run in runs:
        for step, rec in run.effective().items():
            for m in rec.get("metrics") or {}:
                steps_logging.setdefault(m, set()).add(step)
    out: dict[str, dict[str, float]] = {}
    for run in runs:
        named: dict[str, float] = {}
        for step, rec in run.effective().items():
            for m, v in (rec.get("metrics") or {}).items():
                named[f"{step}.{m}" if len(steps_logging[m]) > 1 else m] = v
        out[run.run_id] = named
    return out


@dataclass
class Hashes:
    plan_hash: str | None
    rows_hash: str | None
    mixed: list[str] = field(default_factory=list)  # why the run's steps disagree


def run_hashes(run: Run) -> Hashes:
    """The run's `plan_hash`/`rows_hash` from its steps' meta. Steps that log a
    plan_hash must agree on it and on rows_hash; a rows_hash that is None in one
    step and set in another is unverified (None), not trusted."""
    plans: set[str] = set()
    rows: set[str | None] = set()
    for rec in run.effective().values():
        meta = rec.get("meta") or {}
        if "plan_hash" in meta or "rows_hash" in meta:
            if meta.get("plan_hash") is not None:
                plans.add(meta["plan_hash"])
            rows.add(meta.get("rows_hash"))
    mixed = []
    if len(plans) > 1:
        mixed.append(f"steps disagree on plan_hash: {sorted(h[:8] for h in plans)}")
    real_rows = {h for h in rows if h is not None}
    if len(real_rows) > 1:
        mixed.append(f"steps disagree on rows_hash: {sorted(h[:8] for h in real_rows)}")
    plan = next(iter(plans)) if len(plans) == 1 else None
    row = next(iter(real_rows)) if len(real_rows) == 1 and None not in rows else None
    return Hashes(plan, row, mixed)


# ------------------------------------------------------------------ config diff


def _flatten(node: Any, prefix: str, out: dict[str, Any]) -> None:
    if isinstance(node, dict) and node:
        for k, v in node.items():
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    else:
        out[prefix] = node


def config_diff(runs: list[Run]) -> dict[str, dict[str, Any]]:
    """dotted path (`<step>.<key>...`) -> {run_id: value} for every leaf whose value
    is not the same in all runs. A leaf one run lacks reads `<absent>`."""
    flat: dict[str, dict[str, Any]] = {}
    for run in runs:
        leaves: dict[str, Any] = {}
        for step, rec in run.effective().items():
            _flatten(rec.get("config") or {}, step, leaves)
        flat[run.run_id] = leaves
    paths = sorted({p for leaves in flat.values() for p in leaves})
    diff = {}
    for p in paths:
        values = {rid: leaves.get(p, ABSENT) for rid, leaves in flat.items()}
        if any(v != next(iter(values.values())) for v in values.values()):
            diff[p] = values
    return diff


# ------------------------------------------------------------------ verdict


@dataclass
class Verdict:
    status: str
    reason: str

    @property
    def comparable(self) -> bool:
        return self.status == COMPARABLE


def verdict(runs: list[Run]) -> Verdict:
    hashes = {r.run_id: run_hashes(r) for r in runs}
    for r in runs:
        h = hashes[r.run_id]
        if h.mixed:
            return Verdict(NOT_COMPARABLE, f"run {r.run_id[:8]} is mixed: {'; '.join(h.mixed)}")
        if h.plan_hash is None:
            return Verdict(NOT_COMPARABLE, f"run {r.run_id[:8]} has no plan_hash (no score or "
                                           "eval step recorded one)")
    if len({h.plan_hash for h in hashes.values()}) > 1:
        return Verdict(NOT_COMPARABLE, "plan_hash differs between runs: "
                       + ", ".join(f"{rid[:8]}={h.plan_hash[:8]}" for rid, h in hashes.items()))
    real = {h.rows_hash for h in hashes.values() if h.rows_hash is not None}
    if len(real) > 1:
        return Verdict(NOT_COMPARABLE, "plan_hash matches but rows_hash differs (different rows in "
                       "the folds): " + ", ".join(f"{rid[:8]}={(h.rows_hash or 'None')[:8]}"
                                                   for rid, h in hashes.items()))
    if any(h.rows_hash is None for h in hashes.values()):
        return Verdict(UNVERIFIED, "plan_hash matches but a run has no rows_hash, so the rows "
                       "in the folds cannot be checked (set an id_column on the CV step)")
    return Verdict(COMPARABLE, "plan_hash and rows_hash match in every run")


# ------------------------------------------------------------------ the whole comparison


def best_by_metric(runs: list[Run], metrics: dict[str, dict[str, float]]) -> dict[str, str]:
    """metric -> run_id of the best value. Only call for a `comparable` verdict.
    Count-like metrics and ties get no entry."""
    from mlpipe.steps.charts import higher_is_better
    from mlpipe.views import NON_SCORE

    best = {}
    names = dict.fromkeys(m for d in metrics.values() for m in d)
    for m in names:
        if NON_SCORE.match(m.rsplit(".", 1)[-1]):
            continue
        vals = {rid: d[m] for rid, d in metrics.items() if isinstance(d.get(m), int | float)}
        if len(vals) < 2 or len(set(vals.values())) == 1:
            continue
        pick = max if higher_is_better(m.rsplit(".", 1)[-1]) else min
        best[m] = pick(vals, key=vals.get)
    return best


def compare(runs: list[Run]) -> dict:
    """Everything `mlpipe compare` prints, as plain data (also its `--json`):
    runs, metrics (run_id -> name -> value), config_diff, hashes, verdict
    {status, reason}, and `best` (metric -> run_id) present only when comparable."""
    metrics = run_metrics(runs)
    v = verdict(runs)
    out = {
        "runs": [{"run_id": r.run_id, "label": r.label, "tag": r.tag, "ended_at": r.ended_at}
                 for r in runs],
        "metrics": metrics,
        "config_diff": config_diff(runs),
        "hashes": {r.run_id: {"plan_hash": (h := run_hashes(r)).plan_hash, "rows_hash": h.rows_hash,
                              "mixed": h.mixed} for r in runs},
        "verdict": {"status": v.status, "reason": v.reason},
    }
    if v.comparable:
        out["best"] = best_by_metric(runs, metrics)
    return out
