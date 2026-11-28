# ADR-0014: Optional dependencies for wavelet filters, the UMAP reference graph and shrec experiments

- Status: Accepted (owner installed the packages 2026-11-27; see Outcome)
- Date: 2026-11-23
- Deciders: nanthony (installs are a host-side step), Claude

## Context

work/0016 adds time-series, graph and latent-space experiments. The owner asked which
packages they need and how to install them. Evidence, with sources, is in
[work/0016-series-graph-latent/dependency-research.md](../../work/0016-series-graph-latent/dependency-research.md)
(checked against PyPI on 2026-11-23, under this repo's wheels-only policy and the
`exclude-newer = 2026-09-21` quarantine, for Python 3.13, numpy 2.5.2, torch 2.13).

## Decision

1. **Nothing new is mandatory.** minGRU, GraphSAGE and ChebNet are written in plain
   torch in `backends/`; the fuzzy (UMAP) graph uses scikit-learn's exact kNN plus our
   own membership computation; the Haar filter bank is numpy. The builtin demos run on
   the current lock.
2. **Two optional extras**, imported lazily, each behind an error that names the extra:
   - `wavelet = ["PyWavelets"]` — filter coefficients for wavelets other than Haar
     (`wavelet.wavelet=db4`, …). PyWavelets 1.10.0: cp313 wheel, numpy < 3, MIT/BSD.
     No lower bound: 1.10.0 needs Python >= 3.12 and this project supports 3.11, so a
     `>=1.10` pin has no solution (tried 2026-11-27); only `Wavelet(...).dec_lo` is
     used, which every release has.
   - `umap = ["umap-learn"]` — `graph.method=umap-learn`, the library's own
     `fuzzy_simplicial_set`, as a parity reference and for approximate kNN on large
     tables. Pin `umap-learn>=0.5.12,<0.6` with `numba>=0.67` (0.67.0 is the first
     numba that supports numpy 2.5; 0.66 would force numpy down). Pure-Python wheel;
     brings numba, llvmlite and pynndescent.
3. **shrec is not a dependency of mlpipe.** It is an unpublished sibling repo, and a
   path source in this library's manifest would break every host that pins a tag. The
   shrec experiment (`experiments/shrec_drivers.py`) is host-style code; it needs shrec
   importable plus shrec's own two packages missing here, `statsmodels` and
   `graspologic-native`. These go in a development dependency group (`shrec`), which is
   never part of the published metadata.
4. **Not adopted:** `torch-geometric` (no stated torch 2.13 support at the cutoff; its
   compiled companions have no torch 2.13 wheels on PyPI), `dgl` (unmaintained),
   `minGRU-pytorch` (the model is ~40 lines; a dependency buys nothing), `ptwt`
   (EUPL-1.2 licence), `ssqueezepy` (needs numba, wheel unverified).

## Install commands (host side, or in the sandbox while the registries are open)

From the mlpipe checkout. Each edits `pyproject.toml` and `uv.lock`; review the lock
diff before committing.

```bash
uv add --optional wavelet "PyWavelets"
uv add --optional umap "umap-learn>=0.5.12,<0.6" "numba>=0.67"
uv add --group shrec "statsmodels>=0.14" "graspologic-native>=1.2.1,<2"
uv sync --frozen --all-extras --group shrec
```

shrec itself, until a research host repo declares it properly — either of:

```bash
# no install: point at its source for one command
PYTHONPATH=/workspace/shrec/src uv run --no-sync mlpipe run --pipeline experiments.shrec_drivers

# or an editable install into this environment (a later `uv sync` removes it again;
# shrec builds with setuptools, so this needs the sdist-build gate open for that one call)
uv pip install --python "${UV_PROJECT_ENVIRONMENT:-.venv}" --no-deps -e /workspace/shrec
```

## Outcome (2026-11-27)

Installed through the egress window: pywavelets 1.10.0 (1.9.0 locked for Python
3.11), umap-learn 0.5.12, numba 0.68.1, llvmlite 0.50.0, pynndescent 0.7.0,
statsmodels 0.15.0 (with formulaic 1.2.2, patsy, wrapt, interface-meta),
graspologic-native 1.3.1. The lock diff is additions only. The window's 7-day age
gate overrode this repo's `exclude-newer`, so `uv.lock` now records
`2026-11-21` while `pyproject.toml` still says `2026-09-21`; numba 0.68.1,
llvmlite 0.50.0 and pynndescent 0.7.0 are newer than the September cutoff.
The owner chose (2026-11-27) to move `exclude-newer` in `pyproject.toml` to the
lock's value, the combination that was tested; the next re-lock returns to ~14 days.

Verified with them installed: the full suite (umap-learn parity and the PyWavelets
filter tests now run), `graph.method=umap-learn` (edge weights equal the builtin
`fuzzy` method's to float32 precision), `wavelet.wavelet=db4`, and the shrec
experiment with shrec on `PYTHONPATH` and no stand-in.

## Consequences

- The `umap-learn`, PyWavelets and real-shrec paths are untested in the sandbox until
  the install happens; their tests `importorskip` and will start running then.
- `statsmodels` 0.15 adds `formulaic`, whose wheel status was not verified; if the
  wheels-only gate rejects it, pin `statsmodels>=0.14,<0.15`.
- umap-learn 0.5.12 against scikit-learn 1.9 is unverified; the parity test is the check.
- A research host repo (scaffolded from the template once a tag includes work/0015 and
  0016) is the durable home for shrec experiments: there shrec is a normal path or git
  dependency and the `shrec` group here can be dropped.

## Alternatives considered

- Make PyWavelets mandatory and use its DWT directly: its filters are centred and its
  boundary modes pad with future samples, which leaks into a forecasting target; we
  need only its coefficients for a causal filter bank.
- Depend on umap-learn for the graph: a numba toolchain for forty lines of arithmetic,
  with the numpy pin risk above.
