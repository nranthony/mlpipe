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

## 6. Follow-up, 2026-11-30: the three remaining checks

Run in a fresh container: shrec at `/home/user/shrec` (unshallowed, `upstream` remote added
for the diff; nothing committed or checked out there), scratch at
`/root/.cache/mlpipe-scratch/bench`. Raw outputs are in [results/](results/).

**Answer in one paragraph.** The turbulence gap is the scoring protocol, not the code
or the data. The paper scores the *maximum* |Spearman| over time delays between the
reconstruction and the driver (Appendix C, p. 13). Under that rule every shrec version
tested, 2022 pseudotime through today's refactor, scores 0.93–0.98 on turbulence (paper
≈ 0.9). At zero shift it scores ≈ 0.05 because its output has the driver's exact period
(747.5 steps) but sits a quarter-cycle out of phase. The same rule also gives ≈ 0.96 to a
sinusoid at the driver's period with a random phase, and 0.92 to the best single raw
response series, so on this dataset the number measures "found the period", not phase.
The plankton gap is **not** explained by anything tried: shrec reaches 0.4–0.7 under the
lag rule, PCA matches or beats it, and shrec's output never carries the annual cycle.

### 6.1 Step 1: pre-December-2022 versions with late-2022 libraries (`hist2022_eval.py`, `hist2022_run.sh`)

Isolated venv `env2022` built with `uv pip install --exclude-newer 2022-12-01`: Python
3.10.20, numpy 1.23.5, scipy 1.9.3, scikit-learn 1.1.3, scanpy 1.9.1, anndata 0.8.0,
pandas 1.5.2, numba 0.56.4, umap-learn 0.5.3. No shims: each version runs unchanged, with
real scanpy (the pre-2022-12-05 `RecurrenceManifold` is diffusion pseudotime, `sc.tl.dpt`,
from 21 roots). All 76 original-author commits, defaults, `random_state=0`, all series,
zero shift, on fluid and on the three distinct eco files (the 2022-09-02 and 2022-09-11
files are byte-identical; fluid has only ever had one version):

| versions | n | fluid | eco 3000×20 (Sep 2022) | eco 179×18 (Dec 2022) | eco 374×20 (today) |
|---|---|---|---|---|---|
| 2022-08-05 … 2022-12-01 (pseudotime) | 34 | 0.048 | 0.057 | 0.101 | 0.005 |
| 2022-10-07 `7caafff`, `b62aed0` | 2 | 0.234 | 0.035 | NaN crash | NaN crash |
| 2022-12-05 … 2024-01-25 | 24 | 0.053 | 0.064 | 0.179 | 0.093 |
| 2024-02-05 … 2024-10-17 | 11 | 0.054 | 0.077 | 0.187 | 0.078 |
| no `shrec/` package (2022-06/07) | 5 | – | – | – | – |

The scanpy-era code does not score differently (open item 2 closed). Old code on old
libraries matches old code on today's libraries (notes §2) to within 0.01.

### 6.2 Step 2: the paper's scoring protocol (`protocol.py`, `protocol_summary.py`, `fluid_check.py`)

What the paper says about scoring:
- Fig. 2 caption: error bars are "bootstrapped one-sided standard errors around random
  model initializations trained on random subsets of the original time series"
  (Fig. 7 words the same thing as "random subsets of available response series").
- Appendix C: "we compute sliding versions of these pointwise metrics across multiple
  time delays between the true driver z(t) and its reconstruction ẑ(t), and we report the
  maximum. However, we require that the time delay must not exceed 30% of the length".
- Appendix C: performance is reported on a held-out test dataset that is a distinct system,
  which here can only be the `_val` files.
- The repo's own scorer, `benchmarks/benchmark_utils.py::spearman_sliding`, is looser than
  the text: it slides one series forward by 0 … 0.7 T (`range(0, max_len - padding)`,
  `padding = 0.3 T`), so the overlap can shrink to 30% of the series. Its call site for
  Fig. 2 is not in the repo (`combination_benchmarks.ipynb` imports it, then scores at zero shift).

Each fit scored four ways: `zero` (as in §1–4), `text` (max over |delay| ≤ 0.3 T, both
directions), `repo` (`spearman_sliding(y_true, y_pred)` logic verbatim) and `repo_r` (its
arguments swapped). Modes: `full` (one fit, all data), `series50` (random 50% of series,
10 repeats, `random_state` = repeat), `window` (random contiguous 2/3 of the time axis, 10
repeats). PCA and a null (phase-randomised surrogate of shrec's own output) get the same
scoring. shrec rows, mean ± SE over repeats:

| version | data | mode | zero | text | repo | repo_r | PCA, text / repo |
|---|---|---|---|---|---|---|---|
| d5e4737 (2024) | fluid | series50 | 0.05 | 0.94 | 0.94 | 0.94 | 0.59 / 0.66 |
| d5e4737 | fluid | window | 0.03 | 0.95 | 0.97 | 0.96 | 0.29 / 0.77 |
| d5e4737 | fluid_val | series50 | 0.03 | 0.94 | 0.95 | 0.92 | 0.37 / 0.49 |
| d5e4737 | fluid_val | window | 0.03 | 0.98 | 0.98 | 0.98 | 0.26 / 0.78 |
| today | fluid | full | 0.06 | 0.94 | 0.96 | 0.96 | 0.66 / 0.72 |
| today | fluid | series50 | 0.07 | 0.90 | 0.92 | 0.91 | 0.59 / 0.66 |
| today | fluid | window | 0.04 | 0.95 | 0.96 | 0.96 | 0.29 / 0.77 |
| today | fluid_val | full | 0.00 | 0.97 | 0.97 | 0.96 | 0.23 / 0.48 |
| today | fluid_val | series50 | – | – | – | – | not completed: killed for memory (15 GB container), also when run alone |
| today | fluid_val | window (2 of 10, then killed) | 0.01 | 0.97 | 0.98 | 0.99 | 0.18 / 0.64 |
| 3bef51d (pseudotime, 2022) | fluid | series50 (5) | 0.07 | 0.83 | 0.90 | 0.81 | 0.57 / 0.60 |
| d5e4737 | eco | series50 | 0.09 | 0.31 | 0.48 | 0.52 | 0.41 / 0.54 |
| d5e4737 | eco | window | 0.14 | 0.34 | 0.60 | 0.50 | 0.57 / 0.69 |
| d5e4737 | eco_val | full | 0.10 | 0.44 | 0.73 | 0.63 | 0.57 / 0.75 |
| d5e4737 | eco_val | series50 | 0.09 | 0.40 | 0.55 | 0.57 | 0.46 / 0.57 |
| d5e4737 | eco_val | window | 0.17 | 0.49 | 0.59 | 0.70 | 0.62 / 0.75 |
| today | eco | series50 | 0.16 | 0.39 | 0.52 | 0.47 | 0.41 / 0.54 |
| today | eco_val | full | 0.17 | 0.42 | 0.39 | 0.74 | 0.57 / 0.75 |
| today | eco_val | series50 | 0.21 | 0.42 | 0.56 | 0.58 | 0.46 / 0.57 |
| today | eco_val | window | 0.29 | 0.51 | 0.60 | 0.68 | 0.62 / 0.75 |
| 3bef51d | eco_val | series50 (5) | 0.08 | 0.34 | 0.44 | 0.43 | 0.51 / 0.62 |

SEs are ≤ 0.02 on fluid (≤ 0.05 for the 5-repeat 3bef51d rows) and 0.02–0.11 on eco; full tables, nulls included, come from
`protocol_summary.py results/protocol_*.jsonl` (`protocol_current.jsonl` drops 7 `series50`
fluid rows of a killed first attempt; `protocol_current_b.jsonl` reruns them with the same seeds).

What sets the numbers (`fluid_check.py`; d5e4737 and 3bef51d give the same picture):

| data | driver period | shrec output period | best delay | sine at driver period, random phase (text / repo) | best raw series (text / repo) | median raw series (text / repo) |
|---|---|---|---|---|---|---|
| fluid | 747.5 | 747.5 | 172 (d5e4737), −538 (3bef51d) | 0.96 / 0.98 | 0.92 / 0.91 | 0.41 / 0.61 |
| eco | 12.1 | 374 (whole record) | −111 | 0.93 / 0.93 | 0.72 / 0.78 | 0.34 / 0.39 |
| eco_val | 12.2 | 280 (whole record) | ±80 | 0.88 / 0.92 | 0.72 / 0.77 | 0.39 / 0.49 |

- **Turbulence: reproduced, and explained.** shrec recovers the forcing period exactly in
  every version; the phase is arbitrary (a quarter-cycle off in d5e4737, so zero shift
  gives ≈ 0). The delay search restores the phase, giving 0.93–0.98, i.e. the paper's ≈ 0.9.
  PCA does not find the period (0.23–0.77 depending on the scorer), which matches the
  paper's remark that PCA misses this signal. But the score is not specific: any sinusoid at
  the right period reaches ≈ 0.96, and the null (shrec's own spectrum, random phase) gets
  0.78–0.97. The sound reading is "shrec finds the period PCA misses", not "0.95 driver
  reconstruction".
- **Plankton: not reproduced.** Best shrec cells are 0.70–0.74 (eco_val, repo scorer,
  one argument order); typical cells are 0.4–0.6, the same as PCA and the median raw series,
  below the best raw series (0.72–0.78), and far below an annual sine (0.88–0.93). shrec's
  output has no 12-month component in any version: it returns a slow trend over the whole
  record. Nothing here reaches the paper's ≈ 0.85. The paper's plankton set is 20 series ×
  324 points with 28–30% missing values forward-filled; no committed eco file has that
  shape (3000×20, 179×18, 374×20, val 280×20, none with NaN), so the Fig. 2 plankton data
  is probably not in the repo.
- The lag rule matters more than the subset rule: series50 vs full vs window moves shrec by
  < 0.1 on fluid; the choice between the zero / text / repo scorers moves it by up to 0.9.
- `ring_check.py` (today's code): the 2nd and 3rd Laplacian eigenvalues are not degenerate
  (λ3/λ2 = 1.03–1.11), and no mix of the two eigenvectors fixes the fluid phase (best 0.08),
  so the arbitrary phase is not a simple degenerate-pair rotation. Left unexplained.

### 6.3 Step 3: upstream williamgilpin/shrec vs the fork

Upstream `main` is 2 commits past the fork's last original-author commit (merge base =
`d5e4737`, so the fork holds all of upstream's history up to there), both 2026-10-07:
- `140acb5` "bump install version": deletes `benchmarks/` code and notebooks (data kept),
  empties the Sphinx html build, and comments out `use_sparse=` in the
  `data_to_connectivity` calls of `ClassicalRecurrenceClustering` and
  `RecurrenceClustering`. At `d5e4737` `data_to_connectivity` has no `use_sparse`
  parameter, so this fixes a TypeError in those two classes. `RecurrenceManifold`
  (the continuous readout behind Fig. 2) is untouched.
- `49c6d3e` "remove mathematica notebook".
- `eco_*.npy` / `lorenz_*.npy` show as modified upstream, but only the file mode
  changed (644 → 755, identical blobs); the benchmark data is byte-identical.
- The only other upstream ref, `refs/pull/2/head`, is the fork's own refactor
  (nanthony, 2026-06/07), not upstream work.
- The fork changed the benchmark code only in import paths (`shrec.utils` →
  `shrec.utils.utils`) and by restoring `self.ar = 1.2` in `dynamical_systems.py`; no data
  file changed after `d5e4737`.

Nothing upstream touches the benchmark, the eco/fluid data or the scoring.

### 6.4 Also resolved

- Notes §5: `benchmarks/spearman_scores.csv` / `all_scores_agg.json` (100 rows, shrec 0.39,
  PCA 0.21) come from `combination_benchmarks.ipynb`, cell 6: the last 100 of the 150
  `data/combination_regulation` networks, i.e. the paper's Appendix I multiplicative-
  regulation benchmark, scored at zero shift.
- `benchmarks/dump_results/` in git history holds cached outputs for the baselines only
  (DCA, fPCA, CCA, SFA, ICA, GPFA, causal CNN, LFADS), never shrec's.
- `fluid_data_val.npy` has 256 series, not the paper's 64.

## Open (for the owner / the original author)

1. Plankton: which data file produced Fig. 2's ≈ 0.85? The committed files do not match the
   described 20 × 324 set with 28% forward-filled gaps; a request to the original author
   is the only route left.
2. Which scorer was used for Fig. 2: the Appendix C text (|delay| ≤ 0.3 T) or
   `spearman_sliding` (one-way delay up to 0.7 T)? They differ by up to 0.35 on eco.
3. For mlpipe's own shrec benchmark: a lag-maximised score should be reported only next to
   a period-matched null (sinusoid at the driver period, random phase) and the best raw
   series; on periodic drivers the lag rule alone takes a phase-blind answer to ≈ 0.95.
4. (unchanged) Whether the refactor's readout change should be revisited for ECG-like data.
