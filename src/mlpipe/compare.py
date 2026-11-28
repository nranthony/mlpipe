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
`plan_hash` AND `rows_hash` match and neither is None, and, where any run has a
`holdout_hash`, every run's matches. A run's hashes come from the step meta of its
scoring steps (split steps log `split_rows_hash`, which is not compared); when its
steps disagree the run is `mixed` and counts as not comparable. When the verdict is
not `comparable`, no function here names a best run.

Two modes: `compare(runs)` sets runs side by side; `compare_arms(run)` sets the
scoring steps of ONE run side by side (branches inside a run), with the same
hashes, verdict and best rules. The verdict is about the data (rows and holdout),
never the method: a different config or code under the same data is what a
comparison is for, but `code_differs` makes a code difference visible.
"""

from __future__ import annotations

import math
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

    @property
    def short(self) -> str:
        return self.run_id[:8]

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


class Arm(Run):
    """One scoring step of a run, standing in for a run in a within-run comparison.
    `run_id` is the step name, so every function over runs reads an arm unchanged."""

    @property
    def label(self) -> str:
        return self.run_id

    @property
    def short(self) -> str:
        return self.run_id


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
    holdout_hash: str | None = None
    mixed: list[str] = field(default_factory=list)  # why the run's steps disagree


def _agree(name: str, steps_values: list[Any], mixed: list[str]) -> str | None:
    """The one value of a hash across the steps that log it. Steps that disagree
    make the run mixed; a None next to a real value is unverified (None), not
    trusted."""
    real = {v for v in steps_values if v is not None}
    if len(real) > 1:
        mixed.append(f"steps disagree on {name}: {sorted(h[:8] for h in real)}")
    if len(real) == 1 and None not in steps_values:
        return next(iter(real))
    return None


def run_hashes(run: Run) -> Hashes:
    """The run's `plan_hash`/`rows_hash`/`holdout_hash` from its steps' meta. Only
    steps that log a hash take part in it: split steps log `plan_hash` but a
    different `split_rows_hash`, so they say nothing about the scored rows."""
    seen: dict[str, list[Any]] = {"plan_hash": [], "rows_hash": [], "holdout_hash": []}
    for rec in run.effective().values():
        meta = rec.get("meta") or {}
        for name, values in seen.items():
            if name in meta:
                values.append(meta[name])
    mixed: list[str] = []
    plan = _agree("plan_hash", [v for v in seen["plan_hash"] if v is not None], mixed)
    rows = _agree("rows_hash", seen["rows_hash"], mixed)
    holdout = _agree("holdout_hash", seen["holdout_hash"], mixed)
    return Hashes(plan, rows, holdout, mixed)


# ------------------------------------------------------------------ config diff


def _flatten(node: Any, prefix: str, out: dict[str, Any]) -> None:
    if isinstance(node, dict) and node:
        for k, v in node.items():
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    else:
        out[prefix] = node


def _leaves(run: Run, steps: set[str]) -> dict[str, Any]:
    """Every leaf the run's computation is made of: each step's config, constructor
    params and key bindings, and the pipeline's structure config."""
    leaves: dict[str, Any] = {}
    for step, rec in run.effective().items():
        if step not in steps:
            continue
        _flatten(rec.get("config") or {}, step, leaves)
        for part in ("params", "bind"):
            if rec.get(part):
                _flatten(rec[part], f"{step}.{part}", leaves)
    for rec in run.effective().values():
        if rec.get("pipeline"):  # the same resolved dict on every step record
            _flatten(rec["pipeline"], "pipeline", leaves)
            break
    return leaves


def steps_only_in(runs: list[Run]) -> dict[str, list[str]]:
    """step -> run_ids that have it, for steps not in every run."""
    present = {r.run_id: set(r.effective()) for r in runs}
    every = set.intersection(*present.values()) if present else set()
    out: dict[str, list[str]] = {}
    for r in runs:
        for step in r.effective():
            if step not in every:
                out.setdefault(step, []).append(r.run_id)
    return out


def config_diff(runs: list[Run]) -> dict[str, dict[str, Any]]:
    """dotted path -> {run_id: value} for every leaf whose value is not the same in
    all runs: `<step>.<key>...` (config), `<step>.params.<key>`, `<step>.bind.<key>`,
    `pipeline.<key>`. Only steps every run has are diffed; a step one run lacks is
    reported once by `steps_only_in`, not as a pad of `<absent>` leaves. A leaf a
    run lacks inside a shared step reads `<absent>`."""
    shared = set.intersection(*(set(r.effective()) for r in runs)) if runs else set()
    flat = {run.run_id: _leaves(run, shared) for run in runs}
    paths = sorted({p for leaves in flat.values() for p in leaves})
    diff = {}
    for p in paths:
        values = {rid: leaves.get(p, ABSENT) for rid, leaves in flat.items()}
        if any(v != next(iter(values.values())) for v in values.values()):
            diff[p] = values
    return diff


def _cause(a: dict, b: dict) -> str:
    """Why two records of one step have different signatures, most specific first:
    `config`, `params/keys`, `inputs`, else `code` (nothing recorded explains it)."""
    if a.get("config_hash") != b.get("config_hash"):
        return "config"
    if (a.get("params") or {}) != (b.get("params") or {}) or (a.get("bind") or {}) != (b.get("bind") or {}):
        return "params/keys"
    if (a.get("inputs") or {}) != (b.get("inputs") or {}):
        return "inputs"
    return "code"


def steps_differ(runs: list[Run]) -> dict[str, str]:
    """step -> cause, for each step in at least two runs whose signatures differ.
    Against the first run having the step; several causes are comma-joined."""
    out: dict[str, str] = {}
    steps = dict.fromkeys(s for r in runs for s in r.effective())
    for step in steps:
        recs = [r.effective()[step] for r in runs if step in r.effective()]
        if len(recs) < 2 or len({x["signature"] for x in recs}) == 1:
            continue
        causes = sorted({_cause(recs[0], x) for x in recs[1:] if x["signature"] != recs[0]["signature"]})
        if causes:
            out[step] = ",".join(causes)
    return out


# ------------------------------------------------------------------ verdict


@dataclass
class Verdict:
    status: str
    reason: str

    @property
    def comparable(self) -> bool:
        return self.status == COMPARABLE


def _show(hashes: dict[str, Hashes], labels: dict[str, str], attr: str) -> str:
    return ", ".join(f"{labels[rid]}={(getattr(h, attr) or 'None')[:8]}" for rid, h in hashes.items())


def verdict_of(hashes: dict[str, Hashes], labels: dict[str, str]) -> Verdict:
    """The comparability rule over per-run (or per-arm) hashes. Definite
    differences come before missing identity, so the reason names the worse one."""
    for rid, h in hashes.items():
        if h.mixed:
            return Verdict(NOT_COMPARABLE, f"{labels[rid]} is mixed: {'; '.join(h.mixed)}")
        if h.plan_hash is None:
            return Verdict(NOT_COMPARABLE, f"{labels[rid]} has no plan_hash (no score or "
                                           "eval step recorded one: nothing says which rows "
                                           "its metrics were computed on)")
    if len({h.plan_hash for h in hashes.values()}) > 1:
        return Verdict(NOT_COMPARABLE, "plan_hash differs between runs: " + _show(hashes, labels, "plan_hash"))
    if len({h.rows_hash for h in hashes.values() if h.rows_hash is not None}) > 1:
        return Verdict(NOT_COMPARABLE, "plan_hash matches but rows_hash differs (different rows in "
                       "the folds): " + _show(hashes, labels, "rows_hash"))
    held = {h.holdout_hash for h in hashes.values() if h.holdout_hash is not None}
    if len(held) > 1:
        return Verdict(NOT_COMPARABLE, "plan_hash and rows_hash match but holdout_hash differs "
                       "(different holdout rows): " + _show(hashes, labels, "holdout_hash"))
    if any(h.rows_hash is None for h in hashes.values()):
        return Verdict(UNVERIFIED, "plan_hash matches but a run has no rows_hash, so the rows "
                       "scored cannot be checked (a run made before rows_hash existed: re-run it)")
    if held and any(h.holdout_hash is None for h in hashes.values()):
        return Verdict(UNVERIFIED, "holdout identity unverified: one run has a holdout_hash and "
                       "another has none, so the holdout rows cannot be checked")
    return Verdict(COMPARABLE, "plan_hash and rows_hash" + (" and holdout_hash" if held else "")
                   + " match in every run")


def verdict(runs: list[Run]) -> Verdict:
    return verdict_of({r.run_id: run_hashes(r) for r in runs}, {r.run_id: f"run {r.short}" for r in runs})


# ------------------------------------------------------------------ the whole comparison


def best_by_metric(metrics: dict[str, dict[str, float]]) -> dict[str, str]:
    """metric -> id (run_id, or arm step) of the best value. Only call for a
    `comparable` verdict. No entry for: a count-like metric (NON_SCORE), a metric of
    unknown direction (a wrong guess would crown the wrong run), a metric some id
    lacks or has as NaN, and a tie for the best value."""
    from mlpipe.steps.charts import metric_direction
    from mlpipe.views import NON_SCORE

    best = {}
    names = dict.fromkeys(m for d in metrics.values() for m in d)
    for m in names:
        base = m.rsplit(".", 1)[-1]
        direction = metric_direction(base)
        if direction is None or NON_SCORE.search(base):
            continue
        vals = {rid: d.get(m) for rid, d in metrics.items()}
        if len(vals) < 2 or not all(isinstance(v, int | float) and not math.isnan(v) for v in vals.values()):
            continue
        top = (max if direction else min)(vals.values())
        winners = [rid for rid, v in vals.items() if v == top]
        if len(winners) == 1:
            best[m] = winners[0]
    return best


def _assemble(units: list[Run], mode: str, metrics: dict[str, dict[str, float]]) -> dict:
    hashes = {u.run_id: run_hashes(u) for u in units}
    v = verdict_of(hashes, {u.run_id: (f"run {u.short}" if mode == "runs" else f"arm {u.short}")
                            for u in units})
    out = {
        "mode": mode,
        "runs": [{"run_id": u.run_id, "label": u.label, "tag": u.tag, "ended_at": u.ended_at}
                 for u in units],
        "metrics": metrics,
        "config_diff": {}, "steps_only_in": {}, "steps_differ": {}, "code_differs": [],
        "hashes": {rid: {"plan_hash": h.plan_hash, "rows_hash": h.rows_hash,
                         "holdout_hash": h.holdout_hash, "mixed": h.mixed} for rid, h in hashes.items()},
        "verdict": {"status": v.status, "reason": v.reason},
    }
    if v.comparable:
        out["best"] = best_by_metric(metrics)
    return out


def compare(runs: list[Run]) -> dict:
    """Everything `mlpipe compare` prints, as plain data (also its `--json`):
    mode "runs", runs, metrics (run_id -> name -> value), config_diff, steps_only_in
    {step: [run_id]}, steps_differ {step: cause}, code_differs [step], hashes
    {run_id: {plan_hash, rows_hash, holdout_hash, mixed}}, verdict {status, reason},
    and `best` (metric -> run_id) present only when comparable."""
    out = _assemble(runs, "runs", run_metrics(runs))
    out["config_diff"] = config_diff(runs)
    out["steps_only_in"] = steps_only_in(runs)
    out["steps_differ"] = steps_differ(runs)
    out["code_differs"] = [s for s, c in out["steps_differ"].items() if "code" in c.split(",")]
    return out


def arms(run: Run) -> list[Arm]:
    """The run's scoring steps: those whose meta carries a plan_hash and that logged
    metrics (score_*, evaluate, ...). Split and train steps also carry a plan_hash
    (and train logs fold metrics) but mark themselves with `split_rows_hash`: they
    fit, they do not score the rows being compared, so they are not arms.

    A run with no plan_hash anywhere (unsupervised: no split, nothing held out) falls
    back to every step that logged metrics. Those arms have no row identity, so the
    verdict is "not comparable" and nothing is named best; the numbers are still
    shown side by side."""
    records = run.effective()
    scored = [Arm(step, [rec], run.position) for step, rec in records.items()
              if "plan_hash" in (rec.get("meta") or {}) and "split_rows_hash" not in rec["meta"]
              and rec.get("metrics")]
    if scored or any("plan_hash" in (rec.get("meta") or {}) for rec in records.values()):
        return scored
    return [Arm(step, [rec], run.position) for step, rec in records.items() if rec.get("metrics")]


def compare_arms(run: Run) -> dict:
    """The same shape as `compare`, with mode "arms": each scoring step of ONE run is
    a column (`runs[i].run_id` is the step name), metrics keep their plain names, and
    config_diff/steps_* are empty (the arms share one run). Raises ValueError with
    fewer than two arms."""
    units = arms(run)
    if len(units) < 2:
        raise ValueError(f"run {run.short} has {len(units)} scoring step(s) (steps with a plan_hash "
                         "and metrics); within-run comparison needs two or more")
    out = _assemble(units, "arms", {a.run_id: dict(a.records[0]["metrics"]) for a in units})
    out["run"] = {"run_id": run.run_id, "label": run.label, "tag": run.tag}
    return out
