# work/0016 — series, graph and latent-space experiments

investigated-at: `work/0015-generic-experiments 148dcbf` — 2026-11-23. Branch:
`work/0016-series-graph-latent`, stacked on work/0015 (not merged, not tagged).

The owner accepted ADR-0011/0012/0013 on 2026-11-23 and asked for the three example
requests to be made real: shrec drivers → clustering; a UMAP-derived graph → message
passing vs spectral models with and without node features; wavelet bands → minGRU per
band → latent-space inspection. Implementation was pre-approved ("move forward and
implement"); this file is the contract the build agents work to.

## Outcome

Three more families of experiment run through the same verbs (`run`, `compare`,
`view`) with no new core port and, for the builtin demos, **no new dependency**:

| Request | Generic pieces (in `src/mlpipe`) | Runs as |
|---|---|---|
| wavelet bands → minGRU → latent | `steps/series.py` (WaveletStep, WindowStep), `backends/mingru_backend.py`, `steps/latent.py` | `demo-series` |
| UMAP graph → GNN vs spectral, ± features | `steps/graph.py` (GraphStep, SpectralEmbedStep), `steps/graph_train.py`, `backends/graph_backend.py` | `demo-graph` |
| shrec drivers → clustering | `steps/associate.py` (cluster the columns of a series table) | `experiments/shrec_drivers.py` (host-style; needs shrec importable) |

## Evidence and constraints (Confirmed unless marked)

- Sandbox env has numpy 2.5, scipy 1.18, scikit-learn 1.9, torch 2.13 (CUDA), networkx,
  plotly. Missing: `umap-learn` (+ numba, pynndescent), `PyWavelets`, `shrec`,
  `statsmodels`, `graspologic-native`. Installs are a human step (AGENTS.md).
- shrec (`/workspace/shrec`, v0.2.0.dev0) imports `statsmodels` at package import, so it
  cannot be imported here until installed. It already contains the UMAP fuzzy
  simplicial set (`recurrence/simplicial.py`); umap-learn is only its parity reference.
- `Step.code_roots` already anticipates `("shrec.",)` for a sibling library.
- The `ModelBackend` port is row-tabular: `fit(X: DataFrame, y, params)`. A sequence is
  carried as **one window per row** with lag columns, so TrainStep, ScoreStep, BlendStep,
  compare and view are reused unchanged. A node model needs the graph next to the rows,
  which the port cannot carry: it gets its own train step and an optional backend
  capability (`fit_graph`), like `contributions` and `embed` in work/0015.

## Decisions

- **D1 No new mandatory dependency.** minGRU, GraphSAGE and ChebNet are written in plain
  torch; the fuzzy (UMAP) graph in numpy/scipy/scikit-learn; the Haar filter bank in
  numpy. `PyWavelets` (other wavelet filters) and `umap-learn` (reference graph
  construction) are optional, imported lazily, and proposed as extras in ADR-0014.
- **D2 The wavelet transform is causal.** A trailing (à trous) filter bank: a coefficient
  at time t uses samples ≤ t only, so a forecasting target cannot leak through padding or
  a centred filter. `decimate` keeps every 2^level-th row (the band's own resolution).
- **D3 Comparability is not relaxed.** Bands at different resolutions are scored on
  different rows; `compare` will say "not comparable", which is correct. Undecimated
  bands with aligned windows share rows and can be compared and blended.
- **D4 shrec glue is host code.** mlpipe cannot depend on an unpublished sibling repo;
  the adapter lives in `experiments/` at the repo root (not in the wheel) until a
  research host repo exists. **Needs-decision (owner):** where that host repo lives.

## Contracts

Shared rules: steps touch the world only through `ctx`; torch only in `backends/`;
`StrictConfig` for config; outputs tagged with a kind from `mlpipe.kinds` in that kind's
column shape; lazy imports for optional libraries with an error that names the install
command from ADR-0014; nothing in `core/` changes. `backends/registry.py` and
`plugins.py` already list the new kinds and demos (do not edit them).

### S1 — `backends/sequence.py` (no torch)

`lag_column(name, k) -> f"{name}__t-{k}"`; `layout(columns) -> (channels: list[str],
seq_len: int)` parses feature columns named that way and refuses anything else or an
incomplete grid. Column order in a window table is time-major, oldest first:
for k = seq_len-1 … 0, for each channel.

### S2 — `steps/series.py`

- `WaveletStep(levels=3)`, name `wavelet`, input `series_table`, outputs
  `band_d1 … band_dL`, `band_aL` (kind SERIES) and `wavelet_energy` (MATRIX: `band`,
  then one column per channel = share of variance). Config: `order_column="t"`,
  `columns: list[str] | None` (None = every `feature_*` column), `wavelet="haar"` (other
  names read their filter from PyWavelets), `decimate=True`. Every non-transformed
  column (target, ids) is carried. All bands are trimmed to the common valid start so
  undecimated bands hold identical rows.
- `WindowStep`, name `window`, input `series_table`, outputs `feature_table`,
  `feature_validation`. Config: `order_column="t"`, `columns`, `target`, `horizon=1`
  (target at t+h; 0 = same row), `seq_len`, `stride=1`, `block_size` (windows never
  straddle a block; emits `block` for GroupKFoldStep), `warmup=0` (extra rows skipped at
  each block start, to align arms of different seq_len), `validation_fraction=0.2` (the
  last part of time, after a gap of seq_len+horizon rows). Each row: order column (window
  end), `block`, `step` (order spacing of the underlying series), the lag feature
  columns `feature_<c>__t-<k>` (S1), then the target.

### S3 — `backends/mingru_backend.py`: `MinGRUBackend` (kind `mingru`)

minGRU (Feng et al. 2024): `z_t = σ(W_z x_t)`, `h̃_t = W_h x_t`,
`h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t`; stacked layers, linear head on the last state.
Params: `hidden`, `layers`, `dropout`, `lr`, `epochs`, `batch_size`, `seed`,
`vram_budget_gb` (guard before training, as torch_mlp). Inputs standardised with the fit
rows' statistics, stored in the backend. CurveBackend members (`history`,
`feature_importance -> None`). Capabilities: `embed(X)` (final state of the last layer),
`latent(X, layer=-1)`, `saliency(X) -> (rows, seq_len)` (|gradient × input| summed over
channels). Stored on CPU, picklable. Refuses nulls/NaN like torch_mlp.

### S4 — `steps/latent.py`: `LatentStep`, name `latent`

Inputs `model`, `feature_validation` (bind to another window table as needed). Config:
`order_column="t"`, `layer=-1`, `components=3`, `max_rows`, `top=20`. Outputs:
`latent` (EMBEDDING: non-feature columns, then e0…), `latent_timeline` (SERIES: order,
`pc1…`, `speed` = ‖h_t − h_{t−1}‖, `prediction`, target), `saliency_timeline` (SERIES:
order, `saliency` attributed to the absolute time t − k·step and summed over windows),
`saliency_lags` (ATTRIBUTION: feature = `t-k`), `key_moments` (TABLE: order, `source`
∈ {speed, saliency}, `score` = robust z-score; the top rows). Needs a backend with
`latent` and `saliency`; says so otherwise.

### S5 — `steps/demo_series.py`: builtin `demo-series`

Synthetic multichannel series: a slow and a fast hidden driver, observed channels mixing
them, a forecasting target, and a few injected events at times recorded in an `event`
column (ground truth for the latent view). `pipeline.bands` picks arms from
`raw`, `d1…`, `aL`; each arm: WindowStep → GroupKFoldStep (block) → TrainStep(mingru) →
ScoreStep → LatentStep. Default is undecimated with aligned windows so arms are
comparable, plus a blend; `--set wavelet.decimate=true` shows the "not comparable" case.
Small enough for tests (CPU, seconds).

### G1 — `steps/graph.py`

- `GraphStep`, name `graph`, input `feature_table`, outputs `graph_edges`
  (GRAPH_EDGES: `source`, `target` row indices, `weight` = fuzzy membership in (0, 1],
  `distance` = −log weight), `graph_nodes` (GRAPH_NODES: `node`, id columns, `degree`).
  Config: `method` ∈ `fuzzy` (UMAP's smooth-kNN membership + fuzzy union, exact kNN),
  `knn` (unweighted), `umap-learn` (the library's `fuzzy_simplicial_set`, lazy import);
  `k`, `metric`, `scale=True`, `id_columns`, `geodesic=False` (also emit
  `graph_distances`, an npy MATRIX of shortest-path distances, small graphs only).
- `SpectralEmbedStep`, name `spectral`, inputs `graph_edges`, `feature_table`; outputs
  `spectral_table` (the table with `feature_spec<i>` appended, or replacing the features
  when `keep_features=false`), `spectral_embedding` (EMBEDDING). Laplacian eigenmaps of
  the normalised Laplacian. Transductive; the docstring says so.

### G2 — `backends/graph_backend.py`, `steps/graph_train.py`

Capability: `fit_graph(X, y, edges, train_idx, params, eval_idx=None)`,
`predict_graph() -> (n,)`, `embed_graph() -> (n, hidden)`, `history()`. Port types only
(polars, numpy). `GraphSageBackend` (message passing: weighted-mean neighbour
aggregation, concatenated with the node's own state) and `GraphChebBackend` (spectral:
order-K Chebyshev polynomial of the scaled normalised Laplacian). Param
`node_features` (true: the feature columns; false: a learned embedding per node).
Full-batch, sparse, VRAM guard, labels of non-train nodes never enter the loss.
A plain `fit` raises with a pointer to GraphTrainStep.

`GraphTrainStep`, name `graph_train`, inputs `feature_table`, `fold_plan`,
`graph_edges`; outputs `model`, `oof_preds` (PREDICTIONS, TrainStep's shape),
`train_history` (CURVES), `node_embeddings` (EMBEDDING, from the all-rows fit). The
model is transductive: `predict`/`register` cannot serve it, and the docstring says so.

### G3 — `steps/demo_graph.py`: builtin `demo-graph`

Synthetic nodes with community structure where the target is smooth over the graph and
features are noisy. One fold plan; `pipeline.arms` from `tabular` (control: LightGBM on
features), `spectral` (SpectralEmbed → LightGBM), `sage`, `sage_nofeat`, `cheb`,
`cheb_nofeat`. All scored with ScoreStep on the one plan, so `compare` is "comparable".

### A1 — `steps/associate.py`: `AssociateStep`, name `associate`

Input `series_table` (order column first, then one numeric column per item). Outputs
`association` (MATRIX: `item`, then one column per item; |Spearman| by default, sign
ignored because a reconstructed driver's sign is arbitrary), `item_clusters`
(ASSIGNMENTS: `item`, `cluster`; average-linkage on 1 − similarity, `k` or a distance
threshold). Generic: any set of series, not only drivers.

### X1 — `experiments/shrec_drivers.py` (host-style)

`MakeResponses` (synthetic responses, each driven by one of a few hidden drivers, truth
recorded), `DriverStep` (shrec `RecurrenceManifold` per selected series → `drivers`
SERIES; `code_roots = ("shrec.",)`), AssociateStep on the drivers, then per cluster the
consensus driver from all its members (`cluster_drivers`). Reports agreement with the
truth (adjusted Rand index) as a metric.

## Validation

`uv run --no-sync pytest tests/ -q --basetemp=/root/.cache/mlpipe-pytest-<agent>`;
`uv run --no-sync ruff check src tests`; each demo twice through the CLI (second run all
`cached`), then `compare` and `view`. New tests: `tests/test_work0016_series.py`,
`tests/test_work0016_graph.py`, `tests/test_work0016_associate.py`.

## Acceptance

1. `demo-series`: a band arm and the raw arm are "comparable"; with `decimate=true` they
   are not; the latent timeline's top key moments include the injected events.
2. `demo-graph`: six arms comparable; on the synthetic graph a graph arm beats the
   tabular control by more than the fold spread.
3. minGRU: the parallel and step-by-step forms agree; saliency is zero for a channel the
   target ignores (within tolerance) on a constructed case.
4. Fuzzy graph: symmetric, weights in (0, 1], each node's nearest neighbour has
   membership 1 before symmetrisation; matches umap-learn where that is installed.
5. Wavelet: causal (changing samples after t leaves coefficients at ≤ t unchanged);
   Haar bands sum back to the signal.
6. Full suite green, ruff clean, no file in `core/` touched.

## Risks

- Untestable here: the `umap-learn`, PyWavelets and real-shrec paths, until the owner
  installs them. Each is a few lines behind a lazy import; tests `importorskip`.
- Every dense T×T recurrence matrix is O(T²): DriverStep caps and subsamples.
- Core size unchanged; `steps/` and `backends/` grow by roughly 1,200 lines.
