# work/0018 — control check: why shrec trails PCA on its own benchmark files

Opened 2026-11-30 at the owner's question ("why is shrec so bad at the data sets it was
targeted for? do we have an issue? how to perform a control check?"). Findings only;
nothing in the shrec repo was changed. Old shrec versions and data files were extracted
from its git history into scratch (`git archive` / `git show`), never checked out.
Scripts are in [scripts/](scripts/) (they write under `/root/.cache/mlpipe-scratch/bench`).

Score throughout: |Spearman| of the reconstructed driver with the true one, zero shift,
default settings, constant series dropped, at most 48 series (evenly spaced).

## 1. Positive control and version control (`scripts/control.py`)

| Data | PCA | original code (`d5e4737`, 2024-10-17) | today's code |
|---|---|---|---|
| shrec quickstart (synthetic) | 0.05 | 0.00 | 0.80 |
| ecg | 0.68 | 0.72 | 0.58 |
| ecg (val) | 0.45 | 0.59 | 0.56 |
| eco (plankton) | 0.37 | 0.08 | 0.11 |
| gene | 0.34 | 0.25 | 0.25 |
| fluid (turbulence) | 0.23 | 0.09 | 0.11 |
| monkey | 0.18 | 0.04 | 0.04 |

- Today's code works where it is known to work (quickstart), so the install and the
  mlpipe adapter are sound (the adapter gives the same 0.58 on ecg as a direct call).
- The 2026 refactor changed both stages of `RecurrenceManifold` (exp kernel + second
  singular vector → fuzzy simplicial graph + Fiedler vector). It costs ~0.14 on ecg and
  nothing elsewhere: it is not the general explanation. Component swaps (each
  connectivity with each readout) show no consistent pattern (`control_current.json`).

## 2. History sweep (`scripts/hist_run.sh`, `hist_eval.py`)

Every commit by the original author, on today's eco and ecg files:

- 32 versions, 2022-12-05 to 2024-10-17 (the arXiv preprint is 2023-01): eco 0.08–0.09,
  ecg 0.72, with no variation between them beyond that.
- 39 earlier versions call `scanpy` (not installed) and could not be run; 5 have no
  `shrec/` package. Shims used for the rest: `scipy.signal.blackmanharris` (moved),
  `np.percentile(interpolation=)` (renamed).

## 3. Data-file history (`scripts/eco_versions.py`)

`eco_data.npy` was replaced four times (2022-09-02, 2022-09-11, 2022-12-22, 2023-05-02;
shapes 3000x20, 3000x20, 179x18, 374x20). shrec's score on each, original / today's code:
0.08 / 0.08, 0.08 / 0.08, 0.19 / 0.11, 0.08 / 0.11. None is near the paper's figure.

## 4. What the paper reports (PRX 15, 011005, Fig. 2, p. 6; read by eye from the plot)

shrec ≈ 0.9 turbulence, ≈ 0.75 ECG, ≈ 0.5 gene expression, ≈ 0.85 plankton, "we do not
vary any hyperparameters for our proposed method"; error bars are over "random subsets of
the original time series".

- ECG is reproduced (0.72 with the original code).
- Turbulence (0.09) and plankton (0.08–0.19) are not, with any runnable code version or
  data-file version in the repo, at defaults.
- The old notebook (`benchmarks/benchmarks_old.ipynb`) loads these files and calls
  `RecurrenceManifold(random_state=0)`; no different protocol is visible there. The
  script that produced Fig. 2 was not found.

## 5. Other facts

- `benchmarks/spearman_scores.csv` / `all_scores_agg.json` (shrec 0.39, PCA 0.21) hold
  100 rows: another benchmark, not these six files. Its rows were not identified.
- `lorenz_data.npy`: 70 of 288 series correlate above 0.9 with the driver (one at 1.0),
  13 are constant (`scripts/lorenz_check.py`). Not a fair test.
- `monkey_*_val.npy` are byte-identical to the training files; `fluid_driver_val.npy`
  equals `fluid_driver.npy`.

## Open (for the owner / the original author)

1. Which script, data file and scoring produced Fig. 2's turbulence and plankton points?
   Candidates not yet tested: scoring on "random subsets" of series, a sliding or
   windowed score, a preprocessing step (detrending, power transform), or a data file
   that is not the one committed.
2. Whether the pre-December-2022 versions (which need scanpy) score differently.
3. Whether the refactor's readout change should be revisited for ECG-like data.
