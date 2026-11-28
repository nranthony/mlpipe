"""mlpipe CLI — the single write path. Every execution lands in manifests/.

    mlpipe run --pipeline demo --from make_data --to summarize --set k.v=1 --tag exp

`gc --dry-run` only reports store files nothing reaches; deletion is a human step.
"""

from __future__ import annotations

import inspect
import re
import uuid
from pathlib import Path

import typer
import yaml

from mlpipe.core.config import PipelineConfig, validate_config
from mlpipe.core.pipeline import Pipeline, apply_overrides, check_steps
from mlpipe.core.store import LocalCasStore
from mlpipe.plugins import pipeline_module

app = typer.Typer(add_completion=False, no_args_is_help=True)

# One manifest log per pipeline (work/0004 G): a demo run must not land in the
# real pipeline's history. The store stays shared — content addressing dedupes it.
MANIFESTS = typer.Option(None, help="manifest log root (default: manifests/<pipeline>)")
# No default: the CLI is domain-free and names no pipeline of its own.
PIPELINE = typer.Option(
    ..., help="registered pipeline (builtin or mlpipe.pipelines entry point), or a dotted "
              "module path importable from the working directory"
)


def _log_dir(pipeline: str, manifests_dir: Path | None) -> Path:
    return manifests_dir or Path("manifests") / pipeline


@app.command()
def run(
    pipeline: str = PIPELINE,
    from_step: str = typer.Option(
        None, "--from", help="first step to run; upstream must be cached under this config"
    ),
    to_step: str = typer.Option(None, "--to", help="last step to run"),
    set_: list[str] = typer.Option(None, "--set", help="config override key.path=value"),
    tag: str = typer.Option(None, help="experiment tag recorded in manifests"),
    config: Path = typer.Option(None, help="YAML config file (else module default)"),
    store_dir: Path = typer.Option(Path("store"), help="artifact store root"),
    manifests_dir: Path = MANIFESTS,
    as_json: bool = typer.Option(False, "--json", help="machine-readable, keys below"),
) -> None:
    """Run the pipeline's steps (all, or `--from`..`--to`) and log every one to the
    manifest log. Prints one line per step, then one summary line
    `run <run_id[:8]> tag=<tag|-> : N steps (S success, C cached)`.

    --json prints instead: {"run_id", "tag", "steps": [{"step", "status",
    "signature", "outputs": {key: hash}, "metrics": {name: value}}]} (full hashes)."""
    import json

    steps, serve, cfg, top = _load(pipeline, config, set_)
    log_dir = _log_dir(pipeline, manifests_dir)
    pipe = Pipeline(steps, LocalCasStore(store_dir), log_dir, cfg, _make_tracker(top, pipeline),
                    sibling_steps=_siblings(steps + serve, steps, pipeline))
    try:
        pipe.span(from_step, to_step)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--from/--to") from None
    result = pipe.run(from_step, to_step, tag=tag)
    done = result["manifests"]
    run_id = done[0]["run_id"] if done else ""
    if as_json:
        steps_out = [{k: m[k] for k in ("step", "status", "signature", "outputs", "metrics")}
                     for m in done]
        typer.echo(json.dumps({"run_id": run_id, "tag": tag, "steps": steps_out}, indent=2, default=str))
        return
    for m in done:
        _echo_status(m)
    n_ok, n_cached = (sum(m["status"] == s for m in done) for s in ("success", "cached"))
    typer.echo(f"run {run_id[:8]} tag={tag or '-'} : {len(done)} steps ({n_ok} success, {n_cached} cached)")


def _echo_status(m: dict) -> None:
    typer.echo(f"{m['step']:<20} {m['status']:<8} sig={m['signature'][:8]} "
               f"outputs={ {k: h[:8] for k, h in m['outputs'].items()} }")


def _load(
    pipeline: str, config: Path | None = None, overrides: list[str] | None = None
) -> tuple[list, list, dict, PipelineConfig]:
    """Training steps, serve steps, raw config, and the validated top-level keys
    (tracker, tune, ...). Every command builds through here. `--set` is applied
    first, so it shapes the steps (`pipeline.*`), the tracker and the tune
    settings, not only step subtrees. Both lists share the config, so the top
    level is validated against both lists' names."""
    module = _module(pipeline)
    cfg = yaml.safe_load(config.read_text()) if config else getattr(module, "DEFAULT_CONFIG", {})
    try:
        cfg = apply_overrides(cfg or {}, overrides)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--set") from None
    _check_structure(module, cfg)
    steps, serve = _build(module.build_steps, cfg), _serve_steps(module, cfg)
    names = [s.name for s in steps + serve] + _spare(module)
    return steps, serve, cfg, validate_config(cfg, names)


def _check_structure(module, cfg: dict) -> None:
    """The top-level `pipeline` dict shapes the steps (ADR-0011), so a typo in it
    (`--set pipeline.brnaches=...`) would silently build the default structure.
    A module's `PIPELINE_CONFIG` model validates it; a module whose build_steps
    takes no config has no structure to set at all."""
    from pydantic import ValidationError

    structure = cfg.get("pipeline") or {}
    model = getattr(module, "PIPELINE_CONFIG", None)
    if model is not None:
        try:
            model.model_validate(structure)
        except ValidationError as exc:
            raise typer.BadParameter(f"pipeline: {exc}", param_hint="--set/--config") from None
    elif structure and not inspect.signature(module.build_steps).parameters:
        raise typer.BadParameter(
            f"this pipeline takes no structure parameters (build_steps() has no config argument), "
            f"but config sets pipeline: {structure}", param_hint="--set/--config")


def _build(fn, cfg: dict) -> list:
    """`build_steps(config)` may shape the pipeline from config (ADR-0011);
    a zero-argument one (every host before it) is called as before."""
    return fn(cfg) if inspect.signature(fn).parameters else fn()


def _spare(module) -> list[str]:
    """Step names a config-shaped pipeline (ADR-0011) knows but may not have built
    this time: the keys of its DEFAULT_CONFIG. Their subtrees are accepted like a
    sibling's, so `--set pipeline.branches=["a"]` does not turn the other branch's
    defaults into typos. A key in neither the built steps nor the defaults still
    fails validation."""
    if not inspect.signature(module.build_steps).parameters:
        return []
    return [k for k in getattr(module, "DEFAULT_CONFIG", {}) if k not in PipelineConfig.model_fields]


def _siblings(every: list, ran: list, pipeline: str) -> list[str]:
    """The sibling rule (work/0009 A2): every step name of the module's training
    and serve lists that this Pipeline does not run, plus a config-shaped
    module's unbuilt step names."""
    own = {s.name for s in ran}
    names = [s.name for s in every] + _spare(_module(pipeline))
    return [n for n in dict.fromkeys(names) if n not in own]


def _serve_steps(module, cfg: dict) -> list:
    """`build_serve_steps()` (optional): a source step (no inputs, one output)
    first, a PredictStep last. Without it, serving is `[PredictStep()]` on --input.
    Called by run/tune for names too, so a serve module must import cheaply."""
    from mlpipe.steps.predict import PredictStep

    if not hasattr(module, "build_serve_steps"):
        return [PredictStep()]
    serve = _build(module.build_serve_steps, cfg)
    if not serve or serve[0].inputs or len(serve[0].outputs) != 1:
        raise typer.BadParameter(
            f"{module.__name__}.build_serve_steps(): the first step must be a source "
            "(no inputs, exactly one output)", param_hint="--pipeline"
        )
    if not isinstance(serve[-1], PredictStep):
        raise typer.BadParameter(
            f"{module.__name__}.build_serve_steps(): the last step must be a PredictStep",
            param_hint="--pipeline",
        )
    return serve


def _module(pipeline: str):
    try:
        return pipeline_module(pipeline)
    except KeyError as exc:  # a usage error, not a traceback
        raise typer.BadParameter(exc.args[0], param_hint="--pipeline") from None


def _make_tracker(top: PipelineConfig, pipeline: str):
    if top.tracker.kind == "mlflow":
        from mlpipe.trackers.mlflow_tracker import MlflowTracker

        return MlflowTracker(top.tracker.uri, top.tracker.experiment, pipeline=pipeline)
    return None


@app.command()
def tune(
    pipeline: str = PIPELINE,
    n_trials: int = typer.Option(None, help="trials this invocation (study resumes)"),
    set_: list[str] = typer.Option(None, "--set", help="fixed overrides applied to every trial"),
    config: Path = typer.Option(None),
    store_dir: Path = typer.Option(Path("store")),
    manifests_dir: Path = MANIFESTS,
) -> None:
    """Optuna study over the config-declared search space (tune.space). Each
    trial is a full pipeline run to evaluate: upstream steps whose config the
    trial leaves alone are cache hits, so a space reaching below train (e.g. a
    cleaner knob) recomputes honestly instead of being inert."""
    import optuna

    steps, serve, cfg, top = _load(pipeline, config, set_)
    tcfg = top.tune
    if tcfg is None:
        raise typer.BadParameter(f"pipeline {pipeline!r} config has no `tune` section")
    # Structure is built once, before any trial: a trial's `pipeline.*` value would
    # be recorded as tried while every trial ran the same steps.
    if shaped := [k for k in tcfg.space if k.split(".")[0] == "pipeline"]:
        raise typer.BadParameter(f"tune.space cannot search pipeline structure: {shaped}")
    log_dir = _log_dir(pipeline, manifests_dir)
    pipe = Pipeline(steps, LocalCasStore(store_dir), log_dir, cfg, _make_tracker(top, pipeline),
                    sibling_steps=_siblings(steps + serve, steps, pipeline))
    study = optuna.create_study(
        study_name=tcfg.study,
        storage=tcfg.storage,
        direction=tcfg.direction,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        overrides = []  # the fixed --set is already in cfg
        for key, spec in tcfg.space.items():
            if spec.type == "int":
                value = trial.suggest_int(key, spec.low, spec.high)
            else:
                value = trial.suggest_float(key, spec.low, spec.high, log=spec.log)
            overrides.append(f"{key}={value}")
        result = pipe.run(
            to_step=tcfg.step, overrides=overrides, tag=f"{tcfg.study}-trial{trial.number}"
        )
        metrics = [m for m in result["manifests"] if m["step"] == tcfg.step][-1]["metrics"]
        if tcfg.metric not in metrics:
            raise KeyError(f"tune.metric {tcfg.metric!r} not logged by {tcfg.step}: {sorted(metrics)}")
        return metrics[tcfg.metric]

    study.optimize(objective, n_trials=n_trials or tcfg.n_trials)
    best = study.best_trial
    sets = " ".join(f"--set {k}={v}" for k, v in best.params.items())
    # tune never promotes (ADR-0006): it names the candidate; a human/agent decides.
    typer.echo(
        f"best trial {best.number}: {tcfg.metric}={best.value:.5f} ({tcfg.direction})\n"
        f"to promote: mlpipe run --pipeline {pipeline} {sets}  then  mlpipe promote <bundle>"
    )


def _resolve_bundle(log, prefix: str) -> str:
    hashes = {
        m["outputs"]["model_bundle"] for m in log.entries()
        if m["status"] in ("success", "cached") and "model_bundle" in m["outputs"]
    }
    found = [h for h in hashes if h.startswith(prefix)]
    if len(found) != 1:
        raise typer.BadParameter(f"{prefix!r} matches {len(found)} model bundles in the manifests")
    return found[0]


@app.command()
def promote(
    bundle: str = typer.Argument(help="model_bundle hash (or unique prefix)"),
    alias: str = typer.Option("champion"),
    pipeline: str = PIPELINE,
    config: Path = typer.Option(None),
    store_dir: Path = typer.Option(Path("store")),
    manifests_dir: Path = MANIFESTS,
    baselines: Path = typer.Option(Path("baselines.yaml")),
) -> None:
    """The only way to promote (ADR-0006). Pins the bundle in baselines.yaml with
    the config every lineage step actually ran with, moves the MLflow alias, and
    leaves a manifest. baselines.yaml is the source of truth; the alias is a view.
    The pin goes in the (pipeline, alias) slot; other slots are left as they are."""
    from datetime import UTC, datetime

    from mlpipe.baselines import write_pin
    from mlpipe.core.interfaces import Artifact
    from mlpipe.core.manifest import ManifestLog, git_commit

    log, store = ManifestLog(_log_dir(pipeline, manifests_dir)), LocalCasStore(store_dir)
    full =_resolve_bundle(log, bundle)
    if not store.exists(full):
        raise typer.BadParameter(f"bundle {full[:12]} is not in the store")
    chain = log.lineage(full)
    content = store.load(full)
    name = content.get("model_name", "mlpipe-model")
    steps = {
        m["step"]: {k: m.get(k) for k in ("config", "config_hash", "signature", "git_commit")}
        for m in reversed(chain)
    }
    # plan_hash/target are optional: a bundle from a pipeline without CV or a
    # single named target still promotes; the pin records what the bundle has.
    plan_hash, target = content.get("plan_hash"), content.get("target")
    # The tracker is a view: the pin and the manifest below are the record. A tracker
    # fault (unreachable server, bad URI) warns and leaves registry_version null,
    # it never costs the promotion.
    import warnings

    from mlpipe.core.context import call_tracker

    top = _load(pipeline, config)[3]  # a bad config is still a usage error
    try:
        tracker = _make_tracker(top, pipeline)
    except Exception as exc:  # noqa: BLE001  tracker construction is part of the view too
        warnings.warn(f"tracker unavailable, promoting without a registry entry: "
                      f"{type(exc).__name__}: {exc}", stacklevel=1)
        tracker = None
    version = None
    if tracker is not None:
        meta = {"plan_hash": plan_hash} if plan_hash else {}
        version = call_tracker(tracker, "register_model",
                               Artifact("model_bundle", full, store.path_of(full), meta), name)
        if version is not None:
            call_tracker(tracker, "set_alias", name, alias, version)
    now = datetime.now(UTC).isoformat()
    pinned = {
        "model_name": name, "alias": alias, "registry_version": version,
        "bundle_hash": full, "plan_hash": plan_hash, "target": target,
        "metrics": content.get("metrics", {}), "steps": steps,
        "promoted_at": now, "git_commit": git_commit(),
    }
    write_pin(baselines, pipeline, alias, pinned)
    log.write({
        "step": "promote", "status": "promoted", "signature": f"promote:{alias}:{full}",
        "inputs": {"model_bundle": full}, "outputs": {}, "metrics": {},
        "meta": {"name": name, "alias": alias, "registry_version": version},
        "git_commit": pinned["git_commit"], "started_at": now, "ended_at": now,
        "run_id": uuid.uuid4().hex,
    })
    typer.echo(f"promoted {name}@{alias} -> bundle {full[:8]} (plan {(plan_hash or '-')[:8]}, "
               f"registry v{version}) -> {baselines} [{pipeline}.{alias}]")


@app.command()
def predict(
    bundle: str = typer.Option(None, help="model_bundle hash/prefix (default: baselines.yaml)"),
    alias: str = typer.Option("champion", help="baselines.yaml slot to serve when no --bundle"),
    pipeline: str = PIPELINE,
    input_: Path = typer.Option(
        None, "--input", exists=True, dir_okay=False,
        help="parquet to score in place of the serve list's source step "
             "(required when the pipeline has no build_serve_steps)",
    ),
    set_: list[str] = typer.Option(None, "--set", help="config override key.path=value"),
    tag: str = typer.Option(None, help="tag recorded in the serve manifests"),
    config: Path = typer.Option(None, help="YAML config file (else module default)"),
    store_dir: Path = typer.Option(Path("store")),
    manifests_dir: Path = MANIFESTS,
    baselines: Path = typer.Option(Path("baselines.yaml")),
    out: Path = typer.Option(Path("predictions.parquet")),
) -> None:
    """Serve (ADR-0007): run the pipeline's serve steps with the promoted bundle
    (or an explicit one) seeded, logged to the same manifest log as training, so
    `mlpipe lineage <predictions>` reaches the training run. No tracker.

    A module's optional `build_serve_steps()` lists a source step (no inputs, one
    output; name what it reads in config, e.g. `--set <source>.<key>=N`) through a
    PredictStep. `--input` replaces the source with a snapshot of the file; without
    serve steps, `--input` is required and is scored by `PredictStep()` alone."""
    import shutil
    from datetime import UTC, datetime

    from pydantic import ValidationError

    from mlpipe.baselines import pinned
    from mlpipe.core.interfaces import Artifact
    from mlpipe.core.manifest import ManifestLog, git_commit

    # Order: the name, the bundle, the module contract, then --input (work/0009 A4).
    module = _module(pipeline)
    log_dir = _log_dir(pipeline, manifests_dir)
    log = ManifestLog(log_dir)
    if bundle:
        bundle_hash = _resolve_bundle(log, bundle)
    else:
        pin = pinned(baselines, pipeline, alias)
        if not pin:
            raise typer.BadParameter(
                f"no --bundle and no {pipeline}.{alias} pin in {baselines}; "
                "run `mlpipe promote` first"
            )
        bundle_hash = pin["bundle_hash"]

    stale = [h for h in ("serve_input", "prepare") if hasattr(module, h)]
    if stale:  # a silently ignored prepare would serve unfilled features: wrong, no error
        raise typer.BadParameter(
            f"{module.__name__} defines {' and '.join(stale)}; these hooks are no longer read "
            "(ADR-0007): declare build_serve_steps() ending in PredictStep(prepare=...)",
            param_hint="--pipeline",
        )
    steps, serve, cfg, _ = _load(pipeline, config, set_)
    has_source = hasattr(module, "build_serve_steps")
    if input_ is None and not has_source:
        raise typer.BadParameter(
            f"pipeline {pipeline!r} has no build_serve_steps(); pass --input", param_hint="--input"
        )

    store = LocalCasStore(store_dir)
    if not store.exists(bundle_hash):
        raise typer.BadParameter(f"bundle {bundle_hash[:12]} is not in the store")
    content = store.load(bundle_hash)
    # The PredictStep may be bound (ADR-0011): seeds and lookups use ITS actual keys,
    # not the logical ones it declares.
    ps = serve[-1]
    seeds = [Artifact(ps.actual("model_bundle"), bundle_hash, store.path_of(bundle_hash), {})]
    for key, field in (("model", "model_hash"), ("fitted_transformer", "transformer_hash")):
        h = content.get(field)
        if not h or not store.exists(h):
            raise typer.BadParameter(f"bundle {bundle_hash[:12]}: {key} {h} is not in the store")
        seeds.append(Artifact(ps.actual(key), h, store.path_of(h), {}))

    # --input replaces the source step (or, without one, feeds PredictStep directly)
    run_steps = serve[1:] if input_ is not None and has_source else serve
    pipe = Pipeline(run_steps, store, log_dir, cfg, tracker=None,
                    sibling_steps=_siblings(steps + serve, run_steps, pipeline))
    try:  # before anything is written
        pipe.resolved_config()
    except (TypeError, ValidationError) as exc:  # config errors are usage errors
        raise typer.BadParameter(str(exc), param_hint="--set/--config") from None

    if input_ is not None:
        key = serve[0].actual(serve[0].outputs[0]) if has_source else ps.actual(ps.frame_key)
        frame = store.save(input_, key, ext="parquet")  # streamed snapshot
        seeds.append(frame)
        now = datetime.now(UTC).isoformat()
        # lineage would otherwise stop at a bare hash
        record = {
            "step": "input", "status": "success", "signature": f"input:{frame.content_hash}",
            "inputs": {}, "outputs": {key: frame.content_hash}, "metrics": {},
            "meta": {"file": str(input_), "bytes": input_.stat().st_size},
            "git_commit": git_commit(), "tag": tag, "started_at": now, "ended_at": now,
            "run_id": uuid.uuid4().hex,
        }
        log.write(record)
        _echo_status(record)

    result = pipe.run(tag=tag, seeds=seeds)
    for m in result["manifests"]:
        _echo_status(m)

    preds = result["artifacts"][ps.actual("predictions")]
    shutil.copyfile(preds.path, out)  # same bytes: the file's sha256 is the artifact hash
    rows = result["manifests"][-1]["meta"].get("rows")
    typer.echo(
        f"{content.get('model_name', '?')} (bundle {bundle_hash[:8]}, "
        f"plan {(content.get('plan_hash') or '-')[:8]}) -> {out} ({rows} rows, "
        f"predictions {preds.content_hash[:8]})"
    )


@app.command()
def lineage(
    content_hash: str,
    pipeline: str = PIPELINE,
    manifests_dir: Path = MANIFESTS,
) -> None:
    from mlpipe.core.manifest import ManifestLog

    log = ManifestLog(_log_dir(pipeline, manifests_dir))
    produced = {h for m in log.entries() for h in m["outputs"].values()}
    found = [h for h in produced if h.startswith(content_hash)]
    if len(found) != 1:  # an unknown hash must not print an empty, "successful" lineage
        raise typer.BadParameter(f"{content_hash!r} matches {len(found)} artifacts in the manifests")
    for m in log.lineage(found[0]):
        typer.echo(f"{m['step']:<20} sig={m['signature'][:8]} "
                   f"commit={(m['git_commit'] or '?')[:8]} inputs={list(m['inputs'])}")


def latest_by_step(entries: list[dict], order: list[str]) -> list[dict]:
    """The newest completed manifest per step, in pipeline order (steps the module
    no longer lists come last)."""
    latest = {m["step"]: m for m in entries if m["status"] in ("success", "cached")}
    rank = {name: i for i, name in enumerate(order)}
    return sorted(latest.values(), key=lambda m: rank.get(m["step"], len(rank)))


@app.command()
def show(
    pipeline: str = PIPELINE,
    step: list[str] = typer.Option(None, "--step", help="only these steps (repeatable)"),
    as_json: bool = typer.Option(False, "--json", help="full records, for agents and scripts"),
    run_sel: str = typer.Option(None, "--run", help="a run_id prefix or tag (see `mlpipe runs`); "
                                                    "default: each step's latest"),
    set_: list[str] = typer.Option(None, "--set", help="config override key.path=value; only "
                                   "matters for the step order of a config-shaped pipeline"),
    config: Path = typer.Option(None, help="YAML config file (else module default)"),
    store_dir: Path = typer.Option(Path("store")),
    manifests_dir: Path = MANIFESTS,
) -> None:
    """Read-only map from each step's latest completed run to its outputs' store
    files: what a report (ADR-0010) reads. Prints no data and writes nothing.
    `--run` shows that run's steps instead (a tag matching several runs takes
    the newest). `--config`/`--set` build the pipeline as `run` would, so a
    config-shaped pipeline lists its steps in that structure's order."""
    import json

    from mlpipe.core.manifest import ManifestLog

    steps, serve, _, _ = _load(pipeline, config, set_)
    order = [s.name for s in steps + serve]
    store = LocalCasStore(store_dir)
    entries = ManifestLog(_log_dir(pipeline, manifests_dir)).entries()
    if run_sel:
        chosen = _pick_runs(pipeline, manifests_dir, [run_sel])[0]
        entries = [m for m in entries if m.get("run_id") == chosen.run_id]
    records = [m for m in latest_by_step(entries, order) if not step or m["step"] in step]
    if not records:
        raise typer.BadParameter(f"no completed manifests for {pipeline!r}"
                                 + (f" steps {step}" if step else ""))
    out = []
    for m in records:
        outputs = {}
        for key, h in m["outputs"].items():
            path = store.path_of(h) if store.exists(h) else None
            outputs[key] = {"hash": h, "path": str(path) if path else None,
                            "format": path.suffix.lstrip(".") if path else None}
        out.append({k: m.get(k) for k in ("step", "status", "signature", "run_id", "ended_at",
                                          "tag", "git_commit", "config", "metrics", "meta")}
                   | {"outputs": outputs})
    if as_json:
        typer.echo(json.dumps(out, indent=2, default=str))
        return
    for r in out:
        typer.echo(f"{r['step']:<14} {r['status']:<7} sig={r['signature'][:8]} "
                   f"at={(r['ended_at'] or '')[:19]}")
        for key, o in r["outputs"].items():
            typer.echo(f"    {key:<20} {o['hash'][:8]}  {o['path'] or '(not in store)'}")
        if r["metrics"]:
            shown = ", ".join(f"{k}={v:.4g}" for k, v in sorted(r["metrics"].items()))
            typer.echo(f"    metrics: {shown}")


# ----------------------------------------------------------------- agent surface (C14)
# describe / runs / compare / view only read: they never write to store/ or
# manifests/ (ADR-0010), so they do not construct a store or log that would create
# a missing directory.


def _read_runs(pipeline: str, manifests_dir: Path | None):
    from mlpipe.compare import group_runs
    from mlpipe.core.manifest import ManifestLog

    log_dir = _log_dir(pipeline, manifests_dir)
    if not (log_dir / "index.jsonl").exists():
        raise typer.BadParameter(f"no manifests for {pipeline!r} under {log_dir}: run it first",
                                 param_hint="--pipeline")
    runs, legacy = group_runs(ManifestLog(log_dir).entries())
    if not runs:
        raise typer.BadParameter(f"no runs recorded for {pipeline!r} under {log_dir}")
    return runs, legacy


def _pick_runs(pipeline: str, manifests_dir: Path | None, selectors: list[str]) -> list:
    """Runs for selectors, in the order given. A note about a tag that matched
    several runs goes to stderr, so `--json` on stdout stays parseable."""
    from mlpipe.compare import SelectorError, resolve

    runs, _ = _read_runs(pipeline, manifests_dir)
    picked = []
    for sel in selectors:
        try:
            run, note = resolve(runs, sel)
        except SelectorError as exc:
            raise typer.BadParameter(str(exc), param_hint="--run/--runs") from None
        if note:
            typer.echo(f"note: {note}", err=True)
        picked.append(run)
    return picked


def _schema(step) -> dict | None:
    model = getattr(step, "config_model", None)
    if model is None:
        return None
    try:
        return model.model_json_schema()
    except Exception as exc:  # noqa: BLE001  a type pydantic cannot describe must not hide the rest
        return {"error": f"{type(exc).__name__}: {exc}"}


def _effective(step, cfg: dict) -> dict | None:
    """What the step would run with: its config model applied to the pipeline's
    resolved config subtree (the model's own defaults only where the config is
    silent). None if the step has no model or the subtree does not validate."""
    model = getattr(step, "config_model", None)
    if model is None:
        return None
    try:
        return model.model_validate(cfg.get(step.name) or {}).model_dump(mode="json")
    except Exception:  # noqa: BLE001  describe reports; an invalid subtree fails at run
        return None


def _step_info(step, cfg: dict) -> dict:
    info = {
        "name": step.name,
        "class": f"{type(step).__module__}.{type(step).__qualname__}",
        "inputs": [step.actual(k) for k in step.inputs],
        "outputs": [step.actual(k) for k in step.outputs],
        "config_schema": _schema(step),
        "effective_config": _effective(step, cfg),
    }
    if step.key_map:
        info["key_map"] = dict(step.key_map)  # logical key -> actual registry key
    return info


def _fields(schema: dict | None, effective: dict | None = None) -> str:
    if schema is None:
        return "no config"
    props = schema.get("properties")
    if props is None:
        return "config schema unavailable"
    eff = effective or {}
    return ", ".join(f"{k}={eff[k]!r}" if k in eff else f"{k}={v['default']!r}" if "default" in v else k
                     for k, v in props.items()) or "no fields"


@app.command()
def describe(
    pipeline: str = PIPELINE,
    config: Path = typer.Option(None, help="YAML config file (else module default)"),
    set_: list[str] = typer.Option(None, "--set", help="config override key.path=value"),
    as_json: bool = typer.Option(False, "--json", help="machine-readable, keys below"),
) -> None:
    """What a pipeline is, without reading its source: steps in order with their
    ACTUAL input/output keys (after any binding), each config model, the serve
    steps, and the default config (with --config/--set applied; this is what the
    steps were built from for config-shaped pipelines).

    --json: {"pipeline", "steps": [S], "serve_steps": [S], "config": {...}} where S =
    {"name", "class", "inputs": [key], "outputs": [key], "config_schema": JSON
    schema | null, "effective_config": {field: value} | null, "key_map"?: {logical:
    actual}, "default_serve_step"?: true}. A step's config lives under config[name];
    `effective_config` is that subtree validated by the step's model, so it shows
    the value the step runs with (the pipeline's, else the model's default).
    `default_serve_step` marks the PredictStep a module gets when it defines no
    build_serve_steps: it needs a model_bundle and `--input`."""
    import json

    steps, serve, cfg, _ = _load(pipeline, config, set_)
    try:  # the shape errors `run` would raise, without creating a manifest log
        check_steps(steps)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--pipeline") from None
    doc = {"pipeline": pipeline, "steps": [_step_info(s, cfg) for s in steps],
           "serve_steps": [_step_info(s, cfg) for s in serve], "config": cfg}
    if not hasattr(_module(pipeline), "build_serve_steps"):
        doc["serve_steps"][0]["default_serve_step"] = True
    if as_json:
        typer.echo(json.dumps(doc, indent=2, default=str))
        return
    for title, group in (("steps", doc["steps"]), ("serve steps", doc["serve_steps"])):
        typer.echo(f"{title}:")
        for i, s in enumerate(group, 1):
            note = "  (default serve step; needs a model_bundle and --input)" if s.get("default_serve_step") else ""
            typer.echo(f"  {i}. {s['name']}  ({s['class']}){note}")
            typer.echo(f"       in:     {', '.join(s['inputs']) or '-'}")
            typer.echo(f"       out:    {', '.join(s['outputs']) or '-'}")
            typer.echo(f"       config: {_fields(s['config_schema'], s['effective_config'])}")
    typer.echo("\nconfig:")
    typer.echo(yaml.safe_dump(json.loads(json.dumps(cfg, default=str)), sort_keys=False).rstrip())


NOISE = re.compile(r"(^|\.)(fold\d+_|n_|best_iteration|final_iteration)")


def _short(h: str | None) -> str:
    return h[:8] if h else "-"


@app.command("runs")
def runs_cmd(
    pipeline: str = PIPELINE,
    limit: int = typer.Option(20, min=1, help="newest N runs"),
    as_json: bool = typer.Option(False, "--json", help="machine-readable, keys below"),
    manifests_dir: Path = MANIFESTS,
) -> None:
    """One row per run (records sharing a run_id), newest first. Records without
    a run_id (logs from before run grouping) and promote records are skipped and
    counted. Metrics are named `<step>.<metric>` only when two steps log the same
    name (the same rule as `compare`).

    --json: {"pipeline", "legacy_records_skipped": n, "runs": [{"run_id", "tag",
    "ended_at", "steps": {"success","cached","failed"}, "metrics": {name: value},
    "plan_hash", "rows_hash", "holdout_hash", "mixed": [why]}]}. Hashes are full; null when no step
    recorded one."""
    import json

    from mlpipe.compare import run_hashes, run_metrics

    runs, legacy = _read_runs(pipeline, manifests_dir)
    shown = list(reversed(runs))[:limit]
    metrics = run_metrics(shown)
    rows = []
    for r in shown:
        h = run_hashes(r)
        rows.append({"run_id": r.run_id, "tag": r.tag, "ended_at": r.ended_at, "steps": r.counts(),
                     "metrics": metrics[r.run_id], "plan_hash": h.plan_hash,
                     "rows_hash": h.rows_hash, "holdout_hash": h.holdout_hash, "mixed": h.mixed})
    if as_json:
        typer.echo(json.dumps({"pipeline": pipeline, "legacy_records_skipped": legacy, "runs": rows},
                              indent=2, default=str))
        return
    typer.echo(f"{'run':<9} {'ended':<19} {'tag':<14} {'ok':>3} {'cached':>6} {'failed':>6}  "
               f"{'plan':<8} {'rows':<8}")
    for r in rows:
        c = r["steps"]
        typer.echo(f"{r['run_id'][:8]:<9} {r['ended_at'][:19]:<19} {(r['tag'] or '-')[:14]:<14} "
                   f"{c['success']:>3} {c['cached']:>6} {c['failed']:>6}  "
                   f"{_short(r['plan_hash']):<8} {_short(r['rows_hash']):<8}"
                   + ("  MIXED" if r["mixed"] else ""))
        # the headline scores: per-fold and iteration bookkeeping stay in --json
        items = sorted((k, v) for k, v in r["metrics"].items()
                       if isinstance(v, int | float) and not NOISE.search(k))
        if items:
            typer.echo("          " + ", ".join(f"{k}={v:.4g}" for k, v in items[:6])
                       + (f"  (+{len(items) - 6} more)" if len(items) > 6 else ""))
    if legacy:
        typer.echo(f"({legacy} records without a run_id skipped)")


def _fmt_cell(v) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _code_warning(c: dict) -> str:
    return (f"CODE DIFFERS in step(s) {', '.join(c['code_differs'])}: same config, params, keys and "
            "inputs but a different signature, so the step's code changed. The verdict is about the "
            "data, not the method; this is what the runs are being compared on.")


def _compare_text(c: dict) -> str:
    arms = c["mode"] == "arms"
    labels = {r["run_id"]: (r["run_id"] if arms else r["run_id"][:8]) for r in c["runs"]}
    ids = list(labels)
    col = max([len(x) for x in labels.values()] + [12]) + 2
    if arms:
        run = c["run"]
        lines = [f"arms of run {run['run_id'][:8]} tag={run['tag'] or '-'} (scoring steps side by side):"]
        lines += [f"  {labels[i]}" for i in ids]
    else:
        lines = ["runs:"]
        lines += [f"  {labels[r['run_id']]}  tag={r['tag'] or '-'}  ended={r['ended_at'][:19]}"
                  for r in c["runs"]]
    if c["code_differs"]:
        lines += ["", _code_warning(c)]
    best = c.get("best", {})
    names = list(dict.fromkeys(m for d in c["metrics"].values() for m in d))
    lines += ["", "metrics" + ("  (* = best, comparable only)" if best else "") + ":"]
    width = max([len(m) for m in names] + [6]) + 2
    lines.append("  " + "metric".ljust(width) + "".join(labels[i].ljust(col) for i in ids))
    for m in names:
        cells = [(_fmt_cell(c["metrics"][i][m]) + (" *" if best.get(m) == i else "")) if m in c["metrics"][i]
                 else "-" for i in ids]
        lines.append("  " + m.ljust(width) + "".join(x.ljust(col) for x in cells))
    if not arms:
        differ = bool(c["config_diff"] or c["steps_only_in"] or c["steps_differ"])
        lines += ["", "config diff:" + ("" if c["config_diff"] or c["steps_only_in"] else " none")]
        for step, present in c["steps_only_in"].items():
            lines.append(f"  step {step}: only in run {', '.join(labels[i] for i in present)}")
        for path, values in c["config_diff"].items():
            lines.append(f"  {path}: " + "  ".join(f"{labels[i]}={_fmt_cell(values[i])}" for i in ids))
        if c["steps_differ"]:
            lines += ["", "steps whose computation differs (cause):"]
            lines += [f"  {s}: {cause}" for s, cause in c["steps_differ"].items()]
        elif not differ:
            lines += ["", "steps whose computation differs: none"]
    lines += ["", "hashes:"]
    for i in ids:
        h = c["hashes"][i]
        lines.append(f"  {labels[i]}  plan_hash={h['plan_hash'] or '-'}  rows_hash={h['rows_hash'] or '-'}"
                     + (f"  holdout_hash={h['holdout_hash']}" if h.get("holdout_hash") else "")
                     + (f"  MIXED: {'; '.join(h['mixed'])}" if h["mixed"] else ""))
    lines += ["", f"verdict: {c['verdict']['status']} - {c['verdict']['reason']}"]
    return "\n".join(lines)


def _compare_sections(c: dict) -> tuple[list[dict], dict[str, str]]:
    from mlpipe.report import table
    from mlpipe.views import metrics_figure

    label = {r["run_id"]: r["label"] for r in c["runs"]}
    best = c.get("best", {})
    names = list(dict.fromkeys(m for d in c["metrics"].values() for m in d))
    rows = [{"metric": m} | {label[i]: (_fmt_cell(c["metrics"][i][m]) + (" *" if best.get(m) == i else ""))
                             if m in c["metrics"][i] else "-" for i in label} for m in names]
    arms = c["mode"] == "arms"
    diff = [{"key": p} | {label[i]: _fmt_cell(v[i]) for i in label} for p, v in c["config_diff"].items()]
    diff += [{"key": f"step {s}"} | {label[i]: ("present" if i in present else "absent") for i in label}
             for s, present in c["steps_only_in"].items()]
    hashes = [{"run": label[i], "plan_hash": c["hashes"][i]["plan_hash"] or "-",
               "rows_hash": c["hashes"][i]["rows_hash"] or "-",
               "holdout_hash": c["hashes"][i].get("holdout_hash") or "-",
               "mixed": "; ".join(c["hashes"][i]["mixed"])} for i in label]
    v = c["verdict"]
    unit = "arm" if arms else "run"
    sections = [
        {"heading": f"Verdict: {v['status']}", "note": v["reason"] + (
            "" if best else f" No {unit} is named best."), "html": table(hashes)},
    ]
    if c["code_differs"]:
        sections.append({"heading": "Code differs", "note": _code_warning(c)})
    sections.append(
        {"heading": "Metrics", "figure": metrics_figure({label[i]: c["metrics"][i] for i in label}),
         "note": f"Grouped by metric, one bar per {unit}; count-like metrics are in the table only."
                 + (" * marks the best value." if best else ""), "html": table(rows)})
    if not arms:
        causes = [{"step": s, "cause": cause} for s, cause in c["steps_differ"].items()]
        sections += [
            {"heading": "Config differences",
             "note": "Only keys whose values differ between the runs: config, params, bind, pipeline.",
             "html": table(diff) if diff else "<p class='note'>None: the runs share one config.</p>"},
            {"heading": "Steps whose computation differs", "note": "Signature differs; the cause "
             "is config, params/keys, inputs, or code when none of those explains it.",
             "html": table(causes) if causes else "<p class='note'>None.</p>"},
        ]
    sources = {}
    for i, name in label.items():
        sources[f"plan_hash [{name}]"] = c["hashes"][i]["plan_hash"] or "none"
        sources[f"rows_hash [{name}]"] = c["hashes"][i]["rows_hash"] or "none"
        if c["hashes"][i].get("holdout_hash"):
            sources[f"holdout_hash [{name}]"] = c["hashes"][i]["holdout_hash"]
    return sections, sources


@app.command()
def compare(
    pipeline: str = PIPELINE,
    runs: str = typer.Option(..., "--runs", help="two or more run_id prefixes or tags, comma-separated; "
                             "ONE run compares that run's scoring steps (branches) as arms"),
    out: Path = typer.Option(None, "--out", help="also write this comparison as an HTML page"),
    as_json: bool = typer.Option(False, "--json", help="machine-readable, keys below"),
    manifests_dir: Path = MANIFESTS,
) -> None:
    """Metrics side by side, what differs, and whether they may be compared at all
    (ADR-0013): `comparable` only if plan_hash AND rows_hash match (and holdout_hash,
    where a run has one); `row identity unverified` if a hash is missing; else `not
    comparable`. When not `comparable` nothing is named best. A metric of unknown
    direction (not in the known higher/lower lists), with a NaN or missing value,
    count-like, or tied at the top gets no best either. Exit code 0 in every case: it
    reports, it does not gate. Reads manifests only.

    Two or more runs: run-vs-run. ONE run (`--runs X`): within-run comparison, each
    scoring step of that run (a step whose meta has a plan_hash and that logged
    metrics: score_*, evaluate, ...) is a column, labelled by step name, under the same
    hashes, verdict and best rules.

    --json: {"mode": "runs"|"arms", "runs": [{"run_id","label","tag","ended_at"}]
    (in arms mode run_id is the step name), "metrics": {run_id: {name: value}},
    "config_diff": {"<step>.<key>" | "<step>.params.<key>" | "<step>.bind.<key>" |
    "pipeline.<key>": {run_id: value}}, "steps_only_in": {step: [run_id]} (steps not
    in every run), "steps_differ": {step: cause} (config | params/keys | inputs | code),
    "code_differs": [step], "hashes": {run_id: {"plan_hash","rows_hash","holdout_hash",
    "mixed"}}, "verdict": {"status","reason"}, "best": {metric: run_id} (only when
    comparable), "run": {...} (arms mode only: the run), "page" (with --out)}. In arms
    mode config_diff, steps_only_in and steps_differ are empty."""
    import json

    from mlpipe import compare as cmp
    from mlpipe.report import write_report

    picked = _pick_runs(pipeline, manifests_dir, [s.strip() for s in runs.split(",") if s.strip()])
    picked = list({r.run_id: r for r in picked}.values())
    if not picked:
        raise typer.BadParameter("give one run (arms) or two or more runs", param_hint="--runs")
    if len(picked) == 1:
        try:
            c = cmp.compare_arms(picked[0])
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--runs") from None
        lede = f"run {picked[0].label}: " + ", ".join(r["label"] for r in c["runs"])
    else:
        c = cmp.compare(picked)
        lede = f"{len(picked)} runs: " + ", ".join(r.label for r in picked)
    if out:
        sections, sources = _compare_sections(c)
        write_report(out, f"Compare: {pipeline}", sections, sources, lede=lede)
    if as_json:
        typer.echo(json.dumps(c | ({"page": str(out)} if out else {}), indent=2, default=str))
    else:
        typer.echo(_compare_text(c))
        if out:
            typer.echo(f"\nwrote {out}")


PEEK_MAX_COLUMNS = 40


@app.command()
def peek(
    pipeline: str = PIPELINE,
    key: str = typer.Option(..., "--key", help="an output key, as `describe` and `show` list them"),
    run_sel: str = typer.Option(None, "--run", help="a run_id prefix or tag (default: the latest run)"),
    rows: int = typer.Option(20, "--rows", help="rows to print (tables); 0 = all"),
    columns: str = typer.Option(None, "--columns", help="only these columns, comma-separated (tables)"),
    as_json: bool = typer.Option(False, "--json", help="the rows as JSON records"),
    store_dir: Path = typer.Option(Path("store")),
    manifests_dir: Path = MANIFESTS,
) -> None:
    """Print one stored output of a run as numbers: a table's shape, columns and
    first rows; a JSON artifact whole; an array's shape and summary. For reading
    what a view draws (cluster assignments, an association matrix, key moments)
    without writing a script. A table is scanned, not loaded: only the rows and
    columns printed are read, so it is safe on a multi-gigabyte artifact. Read-only."""
    import json

    import numpy as np
    import polars as pl

    run = (_pick_runs(pipeline, manifests_dir, [run_sel])[0] if run_sel
           else _read_runs(pipeline, manifests_dir)[0][-1])
    found = {k: (rec, h) for rec in run.effective().values() for k, h in rec["outputs"].items()}
    if key not in found:
        raise typer.BadParameter(f"run {run.short} has no output {key!r}; it has: {sorted(found)}",
                                 param_hint="--key")
    rec, content_hash = found[key]
    store = LocalCasStore(store_dir)
    kind = (rec.get("kinds") or {}).get(key, "-")
    path = store.path_of(content_hash)
    if path.suffix == ".parquet":
        scan = pl.scan_parquet(path)
        names = scan.collect_schema().names()
        height = scan.select(pl.len()).collect().item()
        wanted = [c.strip() for c in columns.split(",") if c.strip()] if columns else names
        unknown = [c for c in wanted if c not in names]
        if unknown:
            raise typer.BadParameter(f"{key} has no column(s) {unknown}; it has e.g. {names[:12]}",
                                     param_hint="--columns")
        shown = wanted if columns or as_json else wanted[:PEEK_MAX_COLUMNS]
        head = (scan.select(shown) if rows <= 0 else scan.select(shown).head(rows)).collect()
        obj = None
    else:
        obj = store.load(content_hash)
    if obj is None:
        if as_json:
            typer.echo(json.dumps(head.to_dicts(), default=str))
            return
        left_out = len(wanted) - len(shown)
        typer.echo(f"{key}  kind={kind}  hash={content_hash[:8]}  step={rec['step']}  "
                   f"{height} rows x {len(names)} columns"
                   + (f"  (first {len(shown)} columns shown, {left_out} more: use --columns)"
                      if left_out else ""))
        with pl.Config(tbl_rows=head.height, tbl_cols=40, tbl_width_chars=200, fmt_str_lengths=40):
            typer.echo(str(head))
    elif isinstance(obj, np.ndarray):
        info = {"shape": list(obj.shape), "dtype": str(obj.dtype)}
        if obj.size and np.issubdtype(obj.dtype, np.number):
            info |= {"min": float(np.nanmin(obj)), "max": float(np.nanmax(obj)),
                     "mean": float(np.nanmean(obj))}
        typer.echo(json.dumps(info) if as_json else
                   f"{key}  kind={kind}  hash={content_hash[:8]}  step={rec['step']}  array {info}")
    elif isinstance(obj, dict | list):
        typer.echo(json.dumps(obj, indent=None if as_json else 2, default=str))
    else:
        typer.echo(f"{key}  kind={kind}  hash={content_hash[:8]}  step={rec['step']}  "
                   f"{type(obj).__name__} (not printable; load it in a report script)")


@app.command()
def view(
    pipeline: str = PIPELINE,
    runs: str = typer.Option(None, "--runs", help="run_id prefixes or tags, comma-separated "
                                                  "(default: the latest run)"),
    key: list[str] = typer.Option(None, "--key", help="only these output keys (repeatable)"),
    color: str = typer.Option(None, help="column to colour the embedding view by"),
    out: Path = typer.Option(None, "--out", help="page to write "
                             "(default: reports/<pipeline>/<date>-view-<run>.html)"),
    store_dir: Path = typer.Option(Path("store")),
    manifests_dir: Path = MANIFESTS,
) -> None:
    """Render every kind-tagged output of the chosen runs with the view registered
    for its kind (mlpipe.views), runs overlaid on one figure where that makes
    sense. Several outputs of one kind (e.g. one per branch) are overlaid in one view,
    labelled by output key. Kinds without a view are listed on the page, not drawn. The page lists
    every artifact hash it read and, for several runs, the comparability verdict.
    Read-only: writes only the page."""
    from datetime import UTC, datetime

    from mlpipe import compare as cmp
    from mlpipe.report import table, write_report
    from mlpipe.views import PER_KEY, VIEWS, read_for_view

    if runs:
        picked = _pick_runs(pipeline, manifests_dir, [s.strip() for s in runs.split(",") if s.strip()])
    else:
        picked = [_read_runs(pipeline, manifests_dir)[0][-1]]  # newest run
    picked = list({r.run_id: r for r in picked}.values())
    if not store_dir.is_dir():
        raise typer.BadParameter(f"no store at {store_dir}", param_hint="--store-dir")
    store = LocalCasStore(store_dir)  # exists, so this creates nothing

    # kind -> [(output key, run, hash)]. Grouped by kind, not key: several outputs of
    # one kind (branches' oof_preds_plain / oof_preds_clustered) are overlaid in one
    # view, labelled by key, instead of drawn as separate sections.
    groups: dict[str, list[tuple[str, object, str]]] = {}
    for run in picked:
        for rec in run.effective().values():
            for k, kind in (rec.get("kinds") or {}).items():
                if k in rec["outputs"] and (not key or k in key):
                    # series and tables: one group per output key (views.PER_KEY)
                    group = (kind, k) if kind in PER_KEY else (kind, None)
                    groups.setdefault(group, []).append((k, run, rec["outputs"][k]))
    if not groups:
        raise typer.BadParameter(
            "no kind-tagged outputs" + (f" matching {list(key)}" if key else "")
            + " in the chosen runs: kinds are tagged by steps with ctx.put(..., kind=...)")

    sections, sources, problems = [], {}, []
    for (kind, _), items in groups.items():
        keys = list(dict.fromkeys(k for k, _, _ in items))
        name = ", ".join(keys)
        if kind not in VIEWS:
            problems.append({"output": name, "kind": kind, "why": f"no view for kind {kind}"})
            continue
        if len(keys) == 1:
            labelled = {run.label: (k, h) for k, run, h in items}
        elif len(picked) == 1:
            labelled = {k: (k, h) for k, _, h in items}
        else:
            labelled = {f"{run.label} {k}": (k, h) for k, run, h in items}
        thinned = []
        try:
            frames = {}
            for label, (_, h) in labelled.items():
                path = store.path_of(h)
                if path.suffix == ".parquet":
                    frames[label], how = read_for_view(path)
                    if how:
                        thinned.append(f"{label}: {how}")
                else:
                    frames[label] = store.load(h)
            figures = VIEWS[kind](frames, color=color)
        except Exception as exc:  # noqa: BLE001  one bad artifact must not hide the others
            problems.append({"output": name, "kind": kind, "why": f"{type(exc).__name__}: {exc}"})
            continue
        for label, (k, h) in labelled.items():
            sources[f"{k} [{label}]"] = h
        for heading, fig in figures:
            sections.append({"heading": f"{name}: {heading}", "figure": fig,
                             "note": f"kind {kind}; drawn: {', '.join(labelled)}"
                                     + (". Large artifact, " + "; ".join(thinned) if thinned else "")})

    lede = f"{len(picked)} run(s): " + ", ".join(r.label for r in picked)
    if len(picked) > 1:
        c = cmp.compare(picked)
        v = c["verdict"]
        lede += f". Comparability: {v['status']} - {v['reason']}"
        rows = [{"run": r.label, "plan_hash": c["hashes"][r.run_id]["plan_hash"] or "-",
                 "rows_hash": c["hashes"][r.run_id]["rows_hash"] or "-",
                 "holdout_hash": c["hashes"][r.run_id]["holdout_hash"] or "-"} for r in picked]
        sections.insert(0, {"heading": f"Comparability: {v['status']}", "note": v["reason"], "html": table(rows)})
        for r in picked:
            sources[f"plan_hash [{r.label}]"] = c["hashes"][r.run_id]["plan_hash"] or "none"
            sources[f"rows_hash [{r.label}]"] = c["hashes"][r.run_id]["rows_hash"] or "none"
    if problems:
        sections.append({"heading": "Not drawn", "note": "Outputs with a kind this page could not render.",
                         "html": table(problems)})
    path = out or Path("reports") / pipeline / f"{datetime.now(UTC).date().isoformat()}-view-{picked[0].run_id[:8]}.html"
    write_report(path, f"View: {pipeline}", sections, sources, lede=lede)
    typer.echo(f"wrote {path} ({len([s for s in sections if s.get('figure') is not None])} figures, "
               f"{len(problems)} not drawn)")


def _gb(paths) -> str:
    return f"{sum(p.stat().st_size for p in paths) / 1e9:.2f} GB"


@app.command()
def gc(
    dry_run: bool = typer.Option(False, "--dry-run", help="required: gc only reports"),
    keep_days: int = typer.Option(
        30, help="keep everything a manifest from the last N days read or wrote"
    ),
    store_dir: Path = typer.Option(Path("store")),
    manifests_root: Path = typer.Option(
        Path("manifests"), help="every manifest log under here counts (the store is shared)"
    ),
    baselines: Path = typer.Option(Path("baselines.yaml")),
    root_file: list[Path] = typer.Option(
        None, "--root-file", help="file naming bundle hashes to keep (e.g. a host's champion record)"
    ),
) -> None:
    """Report store files that no promoted bundle, pinned baseline, root file or
    recent manifest reaches. Never deletes: removing the listed files is a human step."""
    from mlpipe.gc import collect

    if not dry_run:
        raise typer.BadParameter(
            "gc only reports; deleting is a human step. Pass --dry-run", param_hint="--dry-run"
        )
    r = collect(store_dir, manifests_root, baselines, keep_days, root_files=root_file or [])
    gone = r.unreachable
    pinned = ", ".join(sorted(h[:8] for h in r.bundles)) or "none"
    typer.echo(f"store:       {len(r.files)} artifacts, {_gb(r.files.values())}")
    typer.echo(f"roots:       bundles {pinned}; {r.window_manifests} manifests "
               f"in the last {keep_days} days")
    typer.echo(f"kept:        {len(r.files) - len(gone)} artifacts, "
               f"{_gb(p for h, p in r.files.items() if h not in gone)}")
    typer.echo(f"unreachable: {len(gone)} artifacts, {_gb(r.files[h] for h in gone)}")
    for h in sorted(gone, key=lambda h: -r.files[h].stat().st_size):
        typer.echo(f"  {r.files[h].stat().st_size / 1e9:6.2f} GB  {r.files[h]}  "
                   f"({r.last_written.get(h, 'in no manifest')})")
    if r.other_files:
        typer.echo(f"not artifacts, left alone: {len(r.other_files)}")
        for p in r.other_files:
            typer.echo(f"  {p}")
    if r.missing:
        typer.echo(f"named by a root but absent from the store: {len(r.missing)}")
    for note in r.notes:
        typer.echo(f"note: {note}")
    typer.echo("dry run: nothing deleted. Removing the unreachable files is a human step.")


if __name__ == "__main__":
    app()
