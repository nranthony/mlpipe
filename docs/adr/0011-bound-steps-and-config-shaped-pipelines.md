# ADR-0011: Bound steps, instance parameters in signatures, config-shaped and project-local pipelines

- Status: Accepted (owner, 2026-11-23)
- Date: 2026-11-19
- Deciders: nanthony (to review on branch `work/0015-generic-experiments`), Claude

## Context

A pipeline is an ordered list of steps wired by artifact key. Three things kept it
from expressing more than one linear, one-model flow (work/0015 plan, audit of
2026-11-19):

- Generic steps have a fixed name and fixed keys, so one pipeline cannot hold two
  `train` steps or two feature paths.
- A step's constructor arguments are in no signature. `Scale(1)` → `Scale(10)` in a
  pipeline definition is a stale cache hit (reproduced). Parameterised steps are what
  branching needs, so this had to be closed first.
- `build_steps()` takes no arguments, so the number of branches cannot follow a
  parameter; and a pipeline exists only as an installed entry point, so an agent
  cannot author one and run it in the same session.

## Decision

1. **Instance state is part of a step's signature.** `Step.params()` returns the
   instance's own attributes (functions as `module:qualname`); a value it cannot
   render raises. The payload gains `params` only when non-empty, so steps without
   instance state keep their signatures.
2. **Any step can be bound.** `step.bound(name=…, keys={logical: actual})` returns a
   copy; `RunContext` translates keys, so step code keeps its own logical names. The
   key map is in the signature (`bind`). `mlpipe.compose.branch(steps, label)` renames
   a sub-list in one call. A pipeline refuses duplicate step names and two producers
   of one key.
3. **Pipeline shape may follow config.** `build_steps(config)` and
   `build_serve_steps(config)` may take the config with overrides applied. Structure
   parameters live under the new top-level `pipeline:` key. They are outside
   signatures, so they may reach a step only as its name, keys or constructor
   arguments. `tune` cannot search them.
4. **A pipeline may be a module in the working directory.** `--pipeline` takes a
   registered name or a dotted module path importable from the cwd.
5. The CLI applies `--set` before it builds steps, the tracker and tune settings.

## Consequences

- Branches, ablations and ensembles are a pipeline-definition change, not a library
  change; each branch caches on its own.
- Steps with instance state (`IngestFileStep`, `RegisterStep(recipe=…)`,
  `PredictStep(…)`) move their signatures once.
- `--set tracker.*` and `--set tune.*` now take effect.
- DESIGN.md §1 (Signature) and §7 (entry points) are amended.
- A module-path pipeline runs code from the working directory: the trust of running a
  script there.

## Alternatives considered

- Per-step `name`/key constructor arguments on every step: touches every step and
  every host step; the context-level map needs none.
- `--pipeline <file.py>`: no importable module name, so the code closure cannot be
  hashed.
- Hashing the module that defines `build_steps`: catches constructor edits only when
  they are in that file, and invalidates every step on any edit to it.
