# ADR-0012: Artifact kinds, array artifacts, and views chosen by kind

- Status: Accepted (owner, 2026-11-23)
- Date: 2026-11-19
- Deciders: nanthony (to review on branch `work/0015-generic-experiments`), Claude

## Context

ADR-0010 gave each evaluate step its own HTML chart and gave agents the `report`
skill. That fits one supervised model. Requests the owner expects to make produce
other results — cluster assignments, driver series, graphs, latent embeddings,
attributions — and want several runs or branches in one picture. Today a view cannot
discover what a run produced (manifests record keys and hashes only), charts are
rendered inside steps one run at a time, and the store cannot hold an array (DESIGN.md
§0: "Polars is the canonical in-memory type crossing step boundaries").

## Decision

1. **Outputs may declare a kind.** `ctx.put(..., kind=…)`; the manifest records
   `kinds: {key: kind}`. `mlpipe.kinds` names a small vocabulary with one shape each
   (`predictions`, `curves`, `importance`, `attribution`, `embedding`, `assignments`,
   `graph_nodes`, `graph_edges`, `series`, `matrix`, `array`, `metrics`, `report`,
   `model`, `split`, `table`). It is advisory: a host may use its own kinds.
2. **Genericity lives in output shapes, not in a universal model port.** A graph or
   sequence model is a host step; what it shares with the rest of the system is that
   it emits `predictions`, `curves`, `embedding`, … like everything else.
3. **Views are functions from kind to figure** (`mlpipe.views`), applied outside the
   run by `mlpipe view` and `mlpipe compare`, across one or many runs. They read the
   store and write only under `reports/` or `--out` (ADR-0010's read-only rule).
   Steps keep emitting their own charts; nothing is removed.
4. **Arrays may cross a step boundary** as `npy` artifacts (windows, latents). This
   amends DESIGN.md §0: Polars remains the type for tables; a NumPy array is allowed
   where the data is not a table. pandas, DuckDB and tensor types still never cross.
   No `npz`: zip timestamps would make the content hash non-deterministic.

## Consequences

- An agent can render any run without knowing its pipeline, and overlay branches.
- Anything without a registered view still goes through the `report` skill.
- Kinds are not validated against shapes at `put`; a wrong tag shows up as a view
  error, not a run error.

## Alternatives considered

- Rendering comparison charts inside steps: a step sees one run.
- Typed artifact classes in core: grows the core for what a string tag does.
- Arrow fixed-size lists in parquet for tensors: workable for 2-D, awkward beyond.
