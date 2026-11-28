# mlpipe

A local, modular, agent-operated MLOps pipeline, shipped as a generic library that host
repos pin to a git tag (ADR-0005). Numerai is the real-data test harness
(`--pipeline numerai-example`, ADR-0009), not the product and not a tournament
pipeline; tournament work lives in the numerai repo. [DESIGN.md](DESIGN.md) is the design reference — read it first;
its §0 decisions stand until an ADR changes them, and its contracts describe the
current system. Work proceeds in cycles defined by `goals/cycleN_*.md`, one at a time.

## Start here (session ritual)

1. Read [DESIGN.md](DESIGN.md) if not already in context.
2. Check [goals/STATUS.md](goals/STATUS.md) for the current cycle and its state.
3. Check [work/](work/) for in-flight items and [docs/adr/](docs/adr/) for decisions
   constraining the area you're touching.
4. If `.copier-answers.yml` exists, compare its pinned template version against the
   template repo's latest tag; if behind, propose `/template-sync` before new work.

## Where things live

- System design & boundaries → [DESIGN.md](DESIGN.md) (this repo's architecture doc)
- Cycle roadmap + status/work log → [goals/](goals/) (`STATUS.md` is the change record)
- Why decisions were made → [docs/adr/](docs/adr/) (numbered, append-only; DESIGN.md §0
  holds the founding decisions — changing one of those requires a new ADR)
- Proposals & in-flight items that aren't a cycle → [work/](work/)
  (`NNNN-slug/`: proposal → spec → plan → notes; archive on completion)
- Promoted baseline (written only by `mlpipe promote`, ADR-0006) → `baselines.yaml`
  (absent until the first promote)
- Run data (gitignored, local): `store/` (shared CAS), `manifests/<pipeline>/`, `mlruns/`,
  and agent reports in `reports/<pipeline>/` (ADR-0010)
- Template extraction ownership zones → [TEMPLATE_OWNERSHIP.md](TEMPLATE_OWNERSHIP.md);
  the Copier template for host repos → `copier.yml` + `template/` (ADR-0008; a change
  there ships with the next tag, and `tests/test_template.py` renders it); the brief for
  a host adopting mlpipe into existing code → [docs/adopting.md](docs/adopting.md)
- Repo procedures → `.claude/skills/`: `report` (an agent report from stored artifacts,
  ADR-0010), `experiment` (a hypothesis to a pipeline module, runs and a comparison,
  ADR-0011–0013). Host experiment modules run without installing: `--pipeline
  <dotted.module>`, importable from the working directory; `experiments/` at the repo
  root holds host-style examples that are not in the wheel and may need a library
  mlpipe does not depend on (ADR-0014). Shared procedures (`/myconv:make-plan`, `/myconv:wrap-up`, …) arrive via
  the myconv plugin, never copied into this repo
- Human onboarding → [README.md](README.md)

## Hard rules

- Steps interact with the world ONLY through `RunContext`. No direct file I/O, no
  tracker SDK calls, no model-library imports in step modules outside the backends.
- Polars DataFrames cross step boundaries (NumPy arrays too, as `npy` artifacts);
  Parquet at rest; DuckDB allowed inside a step only. Never let pandas or DuckDB types
  leak across a boundary.
- Only `src/mlpipe/examples/` holds domain code (Numerai: `examples/numerai/`).
  `core/`, `steps/` (generic reusable steps), `backends/`, `trackers/` and `cli.py`
  never import it; `cli.py` names no Numerai artifact. Both rules are test-enforced.
- Core boundary (ADR-0004): `src/mlpipe/core/` imports only the stdlib, the base deps
  and itself (`tests/test_core_boundary.py`). Adapters live outside core
  (`mlpipe.trackers`, `mlpipe.backends`). Size is a soft signal: if the orchestration
  modules (context, manifest, pipeline, signature, store) pass ~600 lines, justify it
  in one sentence in the STATUS.md entry.
- ModelBackend method signatures may only mention our types (polars, numpy, Path,
  FoldPlan). A `torch.Tensor` in a port signature is a bug.
- Config changes go through pydantic schemas. If a new option isn't representable in
  the schema, extend the schema first; never bypass validation.
- Every run goes through the CLI (`mlpipe run` / `tune` / `promote` / `predict` / `lineage`),
  never by importing internals — this guarantees a manifest exists for every execution.
  `describe` / `runs` / `show` / `peek` / `compare` / `view` are read-only (at most an HTML page).
  Reports find artifacts
  with `mlpipe show` and never write to `store/` or `manifests/` (the `report` skill).
- GPU budget is 12 GB VRAM. Flag any model config that would exceed it before running.
- No hosted/cloud storage of run data. Local only. Never commit secrets.

## Definition of done for a cycle

- Acceptance tests in the goal file pass (`pytest tests/ -k cycleN`).
- The block runs via CLI with upstream served from cache (verify a cache hit in the
  manifest log).
- `goals/STATUS.md` updated; a short work-log entry appended there (what changed, what
  was measured, what's pinned in baselines.yaml if anything was promoted).

## When comparing experiments

Cite `plan_hash`, `rows_hash` and (where a holdout was scored) `holdout_hash` for both
runs; use `mlpipe compare`, which applies the rule. If any differs, or one is missing
("row identity unverified"), the comparison is invalid — say so instead of reporting a
winner.

## When blocked

Sandbox blocks (installs, env config, credentials) are human-only boundaries: stop and
prompt, never route around — open a `work/` item recording the exact ask so it survives
the session. New dependencies require a short ADR (status: Proposed).

@AGENTS.local.md
