# work/0016 dependency research

Researched 2026-11-23 against PyPI and upstream repositories (read through the `webfetch` broker; nothing installed).
Cutoff for resolution: nothing published after 2026-09-21. Target: Linux x86_64, CPython 3.13, numpy 2.5.2, scipy 1.18.0, scikit-learn 1.9.0, torch 2.13.0+cu130, pandas 2.3.3, networkx 3.6.1, uv wheels-only.

Method note: PyPI JSON was fetched as `https://pypi.org/pypi/<name>/json` and `https://pypi.org/pypi/<name>/<version>/json` (file lists with upload times), file names from `https://pypi.org/simple/<name>/`. "Release count" is the number of version keys seen in the PyPI JSON (rc/dev versions included unless said). Anything not directly read is marked "unverified".

## Headline

No blocker for umap-learn. `numba 0.67.0` (released 2026-08-11, before the cutoff) declares `numpy<2.6,>=1.22` and its release notes say it adds NumPy 2.5 support, so numpy 2.5.2 stays. Numba 0.66.x (numpy<2.5) is NOT acceptable, but is not what resolves: uv will pick 0.67.0 as the newest allowed. Caveats: 0.68.0 / 0.68.1 (2026-09-30 / 2026-10-27) are past the quarantine and must not be pinned; umap-learn 0.6.0 (2026-11-10) and pynndescent 0.7.0 (2026-10-27) are also past it.

---

## 1. umap-learn, numba, llvmlite, pynndescent

### umap-learn
- Exists: yes. https://pypi.org/project/umap-learn/
- Latest: 0.6.0, 2026-11-10 (after cutoff, unusable). 0.6.0rc1 2026-11-03. Source: https://pypi.org/pypi/umap-learn/json
- Newest on or before 2026-09-21: **0.5.12, uploaded 2026-04-08** (previous: 0.5.11 2026-01-12; 0.5.9.post2 2025-07-03). Source: https://pypi.org/pypi/umap-learn/0.5.12/json
- Wheel: `umap_learn-0.5.12-py3-none-any.whl` (pure Python, installs on cp313 / manylinux x86_64). Same source.
- Declared requirements (0.5.12): `requires_python >=3.9`; `numpy>=1.23` (no upper bound), `scipy>=1.3.1`, `scikit-learn>=1.6`, `numba>=0.51.2`, `pynndescent>=0.5`, `tqdm`. Extras (not installed by default): plot, parametric-umap (tensorflow), tbb, test. Source: same URL.
- 0.6.0 for reference (not usable): `requires_python >=3.10`, `numpy>=2.0`, `numba>=0.60`, adds optional `rinnd` extra.
- Licence: BSD (PyPI field "BSD"; source file header says BSD 3 clause). Repo: https://github.com/lmcinnes/umap
- Established: first release 2017-11-10 (0.1.0); 47 release keys. Maintainer Leland McInnes. No red flag.
- Not verified: whether umap-learn 0.5.12 runs cleanly against scikit-learn 1.9.0 (it only declares `scikit-learn>=1.6`). Unverified; a smoke test after install is warranted.

### numba (the critical dependency)
- Exists: yes. Latest 0.68.1 (2026-10-27). Source: https://pypi.org/pypi/numba/0.68.1/json
- Releases near the cutoff (from per-version JSON):

| version | uploaded | numpy requirement | llvmlite | cp313 manylinux x86_64 wheel |
|---|---|---|---|---|
| 0.66.0 | 2026-07-01 | `numpy<2.5,>=1.22` | `<0.49,>=0.48.0dev0` | yes (manylinux2014 / 2_17) |
| **0.67.0** | **2026-08-11** | **`numpy<2.6,>=1.22`** | `<0.50,>=0.49.0dev0` | yes (`manylinux2014_x86_64.manylinux_2_17_x86_64`) |
| 0.68.0 | 2026-09-30 (after cutoff) | `numpy<2.6,>=1.22` | `<0.51,>=0.50.0dev0` | yes (manylinux_2_27/2_28) |
| 0.68.1 | 2026-10-27 (after cutoff) | `numpy<2.6,>=1.22` | same | yes |

  Sources: https://pypi.org/pypi/numba/0.66.0/json , .../0.67.0/json , .../0.68.0/json , .../0.68.1/json (all `requires_python >=3.10`). Only 0.67.0 appears between 0.66.0 and 0.68.0 in https://pypi.org/simple/numba/.
- **Answer to the critical question:** yes. Newest numba available by 2026-09-21 is **0.67.0**, which declares numpy upper bound **<2.6**, so numpy 2.5.2 is allowed. Release notes: "Numba now adds support for NumPy 2.5" (Version 0.67.0, 11 August 2026): https://numba.readthedocs.io/en/stable/release/0.67.0-notes.html (surfaced via search; note some numpy 2.5 removals affect `numba.np.extensions.cross2d` and `np.row_stack`, irrelevant to umap). numpy 2.5.0 itself was released 2026-06-21 (https://numpy.org/news).
- Python: 0.67.0 `requires_python >=3.10`, cp313 wheel exists; supports 3.13.
- Runtime deps: `llvmlite` (below), `numpy`. Licence: BSD (PyPI field). Homepage https://numba.pydata.org ; repo https://github.com/numba/numba (not shown in PyPI project_urls, which lists only the homepage).
- Established: first upload 2012; hundreds of releases. No red flag.
- Implication if one ignored the quarantine: none needed. If the resolver were somehow pinned to numba 0.66.x, it would force numpy<2.5 (a downgrade); it is not forced here.

### llvmlite
- Needed version for numba 0.67.0: 0.49.x. **0.49.0 uploaded 2026-08-11**, `requires_python >=3.10`, cp313 manylinux2014/2_17 x86_64 wheel present. Source: https://pypi.org/pypi/llvmlite/0.49.0/json . (0.50.0 exists but is post-cutoff presumably; 0.50.0 is what numba 0.68 needs.)
- No runtime deps declared. Licence: BSD-2-Clause AND Apache-2.0 WITH LLVM-exception. Repo: https://github.com/numba/llvmlite. First upload 2014.

### pynndescent
- Latest 0.7.0 (2026-10-27, after cutoff). **Newest on or before cutoff: 0.6.0, 2026-01-08.** Source: https://pypi.org/pypi/pynndescent/json and .../0.6.0/json
- Wheel: `pynndescent-0.6.0-py3-none-any.whl` (pure Python).
- Requires: `scikit-learn>=0.18`, `scipy>=1.0`, `numba>=0.55.0`, `llvmlite>=0.38`, `joblib>=0.11` (no numpy pin, no python pin). joblib is pure Python.
- Licence BSD-2-Clause. Repo https://github.com/lmcinnes/pynndescent. First release 2018-03; 34 release keys. No red flag.

### Other umap-learn runtime deps
- `tqdm`: pure Python (not individually checked; unverified for cp313 but pure-Python wheel is the norm).

---

## 2. PyWavelets (import `pywt`)
- Exists: yes (PyPI name `PyWavelets`, normalised `pywavelets`). https://pypi.org/project/PyWavelets/
- Latest = newest under cutoff: **1.10.0, uploaded 2026-09-07** (1.9.0 was 2025-08-04). Source: https://pypi.org/pypi/PyWavelets/1.10.0/json
- Wheel: `pywavelets-1.10.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` present (also musllinux, win, macOS).
- Requirements: `requires_python >=3.12`, `numpy<3,>=1.26.4` -> numpy 2.5.2 OK. No other runtime deps.
- Licence: MIT AND BSD-3-Clause (license_expression). Repo https://github.com/PyWavelets/pywt . Docs https://pywavelets.readthedocs.io/
- Established: PyPI uploads from 2006; ~22 sdists. No red flag.
- Whether 1.10.0 was tested against numpy 2.5 specifically: unverified (the `<3` bound allows it; wheels are built against numpy 2.x ABI).

---

## 3. statsmodels
- Exists: yes. https://pypi.org/project/statsmodels/
- Latest = newest under cutoff: **0.15.0, uploaded 2026-08-27** (0.14.6 was 2025-12-05). Source: https://pypi.org/pypi/statsmodels/0.15.0/json
- Wheel: `statsmodels-0.15.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl` present (also musllinux x86_64).
- Requirements: `requires_python >=3.10`; `numpy<3,>=1.23.5`, `scipy!=1.9.2,>=1.8`, `pandas!=2.1.0,>=1.4`, `patsy>=0.5.6`, `packaging>=21.3`, `formulaic>=1.1.0` (new in 0.15; patsy retained). numpy 2.5.2, scipy 1.18.0, pandas 2.3.3 all satisfy. Extras (polars etc.) optional.
- `formulaic` wheel/cp313 status: not individually checked (unverified; it is a pure-Python project to my knowledge, unverified here). It is a new transitive dependency vs 0.14.x; check it resolves under the quarantine.
- Licence: BSD-3-Clause. Repo https://github.com/statsmodels/statsmodels
- Established: project dates from ~2010 (unverified from PyPI in this session, JSON was truncated); 39+ sdists on the simple index. No red flag.
- Fallback if formulaic is a problem: 0.14.6 (2025-12-05), `numpy<3,>=1.22.3`, cp313 manylinux x86_64 wheel present, no formulaic dependency.

---

## 4. graspologic-native
- Exists: yes. https://pypi.org/project/graspologic-native/ (maintainers bdpedigo, darthtrevino, dwpryce; Microsoft-origin graspologic ecosystem)
- Latest = newest under cutoff: **1.3.1, uploaded 2026-06-14**. Source: https://pypi.org/pypi/graspologic-native/1.3.1/json
- Wheel: `graspologic_native-1.3.1-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl` (abi3, valid for cp313). Source: https://pypi.org/simple/graspologic-native/
- Requirements: `requires_python >=3.9`; `numpy>=1.24`, `scipy>=1.10` declared (odd for a Rust extension, but as published). numpy 2.5.2 OK.
- Licence: PyPI metadata empty (`license` null); repo README states "MIT license" (https://github.com/graspologic-org/graspologic-native). Repo URL: https://github.com/graspologic-org/graspologic-native (~130 commits).
- Established: first release 2020-11-02 (0.1.0); about 15 final releases (0.1.0, 0.2.0, 1.0.0, 1.0.1, 1.1.0, 1.1.1, 1.2.0-1.2.5, 1.3.0, 1.3.1) plus many `.dev` pre-releases. PyPI page has no long description.
- Red flag: none for existence; it is the Leiden / hierarchical-Leiden Rust backend for graspologic (functions for community detection). No project description on PyPI. Whether its API fits the need was not assessed.

---

## 5. Alternatives

### Wavelets
- `ptwt`: exists; latest 1.0.1 (2025-09-12), 33 releases, first 2021-05-06; pure Python wheel (`py3-none-any`); `requires_python >=3.11`; deps `PyWavelets`, `numpy`, `torch` (unpinned); licence **EUPL-1.2** (copyleft-ish, check compatibility); repo https://github.com/v0lta/PyTorch-Wavelet-Toolbox. Source: https://pypi.org/pypi/ptwt/json . Verdict: viable for GPU/differentiable DWT/SWT; no compiled parts; check licence.
- `ssqueezepy`: exists; latest 0.6.6 (last upload 2025-08-02), first release 2020-12; MIT; deps `numpy`, `numba`, `scipy` (so it inherits the numba constraint, fine with 0.67.0). Repo https://github.com/OverLordGoldDragon/ssqueezepy . Source: https://pypi.org/pypi/ssqueezepy/json . Verdict: only useful for CWT / synchrosqueezing; heavier (numba); not needed for plain DWT. Wheel type not checked (unverified).
- scipy built-in: `scipy.signal.cwt`, `morlet`, `morlet2`, `ricker`, `qmf`, `cascade` were **removed in SciPy 1.15.0** ("Users should use pywavelets instead"). Source: https://docs.scipy.org/doc/scipy/release/1.15.0-notes.html (Expired Deprecations). So scipy 1.18 has no `cwt`. Only `find_peaks_cwt` remains in the signal reference. I did not find any re-introduction in 1.16-1.18 (not exhaustively checked; unverified for 1.18 release notes). Verdict: no scipy fallback; use PyWavelets.

### UMAP graph construction without numba
- `pynndescent` alone: still needs numba and llvmlite (declared above). No help.
- `openTSNE` 1.0.4 (2025-10-27, BSD-3-Clause, first release 2018-12, 27 releases): has cp313 manylinux x86_64 wheel (`opentsne-1.0.4-cp313-cp313-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl`), deps `numpy>=1.16.6`, `scikit-learn>=0.20`, `scipy`; optional extras hnsw (`hnswlib~=0.4.0`) and pynndescent (`pynndescent~=0.5.0`, would need numba). Sources: https://pypi.org/pypi/openTSNE/json , .../1.0.4/json . Verdict: it is t-SNE, not UMAP; it does not provide UMAP's fuzzy simplicial set construction. Which kNN backend it uses by default without extras: unverified. Not a drop-in.
- scikit-learn kNN: `sklearn.neighbors.NearestNeighbors` / `kneighbors_graph` (exact, or KD/ball tree) gives knn indices and distances without numba (sklearn is already in the target set). Verdict: the sensible numba-free route is to compute the kNN with sklearn and implement the fuzzy simplicial set (section 6) with numpy/scipy.sparse; this matches umap's `fuzzy_simplicial_set(knn_indices=..., knn_dists=...)` entry point, which accepts a precomputed kNN (see 0.5.12 signature below). I found no other maintained numba-free UMAP-graph library (search was not exhaustive; unverified).

### Graph neural networks
- `torch-geometric` (PyG): exists; latest **2.8.1, uploaded 2026-07-20** (2.8.0 2026-06-05, 2.8.0.post1 2026-07-20), all before the cutoff. Pure Python (`torch_geometric-2.8.1-py3-none-any.whl`), `requires_python >=3.10`, MIT, 48 release keys, first 2018-05-25. Runtime deps: `aiohttp, fsspec, jinja2, numpy, psutil>=5.8.0, pyparsing, requests, tqdm, xxhash` (torch is NOT a declared dependency; cp313 wheels for aiohttp/xxhash not individually checked, unverified). Repo https://github.com/pyg-team/pytorch_geometric . Sources: https://pypi.org/pypi/torch-geometric/json , https://pypi.org/pypi/torch-geometric/2.8.1/json
  - torch 2.13 support: CHANGELOG for 2.8.0 says "Added PyTorch 2.11 and 2.12 support"; no mention of 2.13 in the 2.8.x entries or in Unreleased (https://raw.githubusercontent.com/pyg-team/pytorch_geometric/master/CHANGELOG.md). Installation docs (latest) show an example with torch 2.12.0 (https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). So official support for torch 2.13 is **unverified/not stated**; being pure Python it will most likely import, but test it.
  - Companion packages are **optional**: docs say "From PyG 2.3 onwards, you can install and use PyG without any external library required except for PyTorch" and "For a basic usage of PyG, these dependencies are fully optional". `torch-cluster` and `torch-spline-conv` are deprecated in favour of `pyg-lib>=0.6.0`. Same docs page.
  - Wheels for torch 2.13 + cu130: the PyG wheel index https://data.pyg.org/whl/torch-2.13.0+cu130.html lists only `pyg_lib` 0.8.0 and 0.9.0 (`cp310-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`, local version `+pt213cu130`). **No `torch-scatter` or `torch-sparse` wheels** are listed for torch 2.13. `pyg-lib` is NOT on PyPI (simple index page not found); `torch-scatter` (last 2.1.2) and `torch-sparse` (last 0.6.18) on PyPI are sdists only (fail the wheels-only policy). Verdict: use `torch-geometric` alone (pure Python, wheel ok); do not plan on the compiled companions; `pyg-lib` would need the extra index `data.pyg.org` and a uv index configuration (a separate trust decision).
- `dgl`: PyPI latest 2.2.1, last upload 2024-05-13; PyPI files for 2.2.1 are Windows-only wheels (cp38-cp312 win_amd64), **no Linux wheel and no cp313 wheel**; requires `torchdata>=0.5.0`. Maintenance: GitHub issue #7904 from users reports "very low visible activity", last release more than a year old (https://github.com/dmlc/dgl/issues/7904). Sources: https://pypi.org/pypi/dgl/json . Verdict: do not use (unmaintained, not installable here).

### minGRU
- Paper: Leo Feng et al., "Were RNNs All We Needed?", arXiv:2410.01201 (v1 2 Oct 2024, v3 28 Nov 2024). https://arxiv.org/abs/2410.01201 (PDF text read from https://arxiv.org/pdf/2410.01201v3).
- PyPI package `minGRU-pytorch` (lucidrains): exists; latest **0.2.1** (last upload 2025-03-13), first release 2024-10-04, 16 releases; `requires_python >=3.9`; deps `einops>=0.8.0`, `torch>=2.4`; licence MIT (Copyright 2024 Phil Wang); repo https://github.com/lucidrains/minGRU-pytorch . Source: https://pypi.org/pypi/minGRU-pytorch/json . Wheel type not checked (unverified; the project is pure Python). Verdict: tiny; the equations are ~20 lines, so reimplementing in-repo is simpler than adding a dependency.
- Equations (paper Sec. 3.1, from the v3 PDF text), with `sigma` the sigmoid and `Linear_dh` a linear map to hidden size:
  - minGRU: `h_t = (1 - z_t) (.) h_{t-1} + z_t (.) h~_t`, `z_t = sigma(Linear_dh(x_t))`, `h~_t = Linear_dh(x_t)` (no dependence on h_{t-1}, no reset gate, no tanh). Parameters O(2 d_h d_x).
  - Parallel scan form: `v_t = a_t (.) v_{t-1} + b_t` with `a_t = 1 - z_t`, `b_t = z_t (.) h~_t`, `v_t = h_t`.
  - Log-space version (Appendix B.2.1): with `k_t = Linear_dh(x_t)`: `log z_t = -Softplus(-k_t)`, `log(1 - z_t) = -Softplus(k_t)`; `log b_t = log z_t + log h~_t`. To keep `h~_t > 0` the paper replaces `h~_t = Linear(x_t)` by `h~_t = g(Linear(x_t))` where `g(x) = x + 0.5` if `x >= 0`, else `sigma(x)`; hence `log g(x) = log(x + 0.5)` if `x >= 0`, else `-Softplus(-x)`. Sequential (inference) mode uses `z_t = sigma(Linear(x_t))`, `h~_t = g(Linear(x_t))`, `h_t = (1 - z_t) h_{t-1} + z_t h~_t`.
  - Log-space scan (Appendix B.1, Listing 5, after Heinsen 2023): `a_star = pad(cumsum(log_coeffs, dim=1), (0,0,1,0))`; `log_h0_plus_b_star = logcumsumexp(log_values - a_star, dim=1)`; `log_h = a_star + log_h0_plus_b_star`; return `exp(log_h)[:, 1:]`, where `log_coeffs = log a_{1:t}` and `log_values = cat(log h_0, log b_{1:t})` (length t+1). Parallel minGRU (Appendix B.3.1): `log_z = -softplus(-k)`, `log_coeffs = -softplus(k)`, `log_h_0 = log_g(h_0)`, `log_tilde_h = log_g(linear_h(x))`, `h = parallel_scan_log(log_coeffs, cat([log_h_0, log_z + log_tilde_h], dim=1))`.
  - Reference implementation (lucidrains, `minGRU_pytorch/minGRU.py`, https://raw.githubusercontent.com/lucidrains/minGRU-pytorch/main/minGRU_pytorch/minGRU.py): same functions `g`, `log_g`, `heinsen_associative_scan_log`; the parallel branch uses `log_coeffs = -F.softplus(gate)`, `log_z = -F.softplus(-gate)`, `log_tilde_h = log_g(hidden)`, `log_values = log_z + log_tilde_h`, and prepends `prev_hidden.log()` (with coeffs padded by one zero step) when a previous hidden state is given; the single-step branch computes `torch.lerp(prev_hidden, g(hidden), gate.sigmoid())`.
  - Note: in the log-space form the hidden state is constrained positive (the paper says h~_t > 0 is enforced), so h_t > 0 always.

---

## 6. UMAP reference details (umap/umap_.py)

Sources: release tag https://raw.githubusercontent.com/lmcinnes/umap/release-0.5.12/umap/umap_.py (matches the newest version under the cutoff) and master https://raw.githubusercontent.com/lmcinnes/umap/master/umap/umap_.py (pre-0.6.0 development; differences noted). Repo: https://github.com/lmcinnes/umap . Line numbers refer to the 0.5.12 tag.

**`smooth_knn_dist(distances, k, n_iter=64, local_connectivity=1.0, bandwidth=1.0)`** (line 132):
- Target: `target = np.log2(k) * bandwidth`, with `k = float(n_neighbors)` passed from `fuzzy_simplicial_set`, bandwidth default 1.0. Here k is n_neighbors **including the point itself** (see below).
- rho: per row, `non_zero_dists = ith_distances[ith_distances > 0.0]`. If `len(non_zero_dists) >= local_connectivity`: `index = floor(local_connectivity)`, `interpolation = local_connectivity - index`; if `index > 0`: `rho = non_zero_dists[index-1]` and, if `interpolation > SMOOTH_K_TOLERANCE`, `rho += interpolation * (non_zero_dists[index] - non_zero_dists[index-1])`; else (`index == 0`) `rho = interpolation * non_zero_dists[0]`. Elif there are some non-zero dists: `rho = max(non_zero_dists)`; otherwise rho stays 0. For `local_connectivity=1`: rho = the smallest **strictly positive** distance in the row (the nearest non-zero distance, so zero-distance duplicates and the self entry at distance 0 are skipped).
- Self counted in the k neighbours: yes in the sense that the kNN arrays handed in have n_neighbors columns with the point itself at column 0 (distance 0) from NNDescent's `neighbor_graph`. The binary-search sum runs `for j in range(1, distances.shape[1])`, i.e. **skips column 0** (the self column), summing n_neighbors-1 terms, while the target is `log2(n_neighbors)`. (With rho from non-zero distances, the self-skip is by position, not by value.)
- Binary search: `n_iter = 64` iterations max (`for n in range(n_iter)`), `lo = 0.0`, `hi = NPY_FLOATMAX`, `mid = 1.0` start. Per iteration `psum = sum_j (1.0 if d <= 0 else exp(-(d/mid)))` with `d = distances[i, j] - rho[i]`. Stop if `abs(psum - target) < SMOOTH_K_TOLERANCE` where **`SMOOTH_K_TOLERANCE = 1e-5`**. If `psum > target`: `hi = mid; mid = (lo+hi)/2`; else `lo = mid; mid = mid*2 if hi >= NPY_FLOATMAX else (lo+hi)/2`. Result `sigma[i] = mid` (stored float32).
- Floor: **`MIN_K_DIST_SCALE = 1e-3`**. If `rho[i] > 0`: `sigma = max(sigma, 1e-3 * mean(distances[i]))` (mean of that row, includes self column and all k entries); else `sigma = max(sigma, 1e-3 * mean_distances)` where `mean_distances = np.mean(distances)` over the whole matrix.
- Differences on master (post-0.5.12): the means exclude non-finite entries (`np.isfinite`), the non-zero distances are taken from finite entries only; algorithm otherwise identical (constants, n_iter=64 unchanged; line 205+ of master).
- Returns `(sigmas, rhos)`.

**`compute_membership_strengths(knn_indices, knn_dists, sigmas, rhos, ...)`** (line 304): for each (i, j) with `knn_indices[i,j] != -1`: if `knn_indices[i,j] == i` (self) -> `val = 0.0` (so the self edge is dropped by `eliminate_zeros`); elif `knn_dists[i,j] - rhos[i] <= 0.0 or sigmas[i] == 0.0` -> `val = 1.0`; else `val = exp(-((knn_dists[i,j] - rhos[i]) / sigmas[i]))`.

**`fuzzy_simplicial_set(...)`** (line 369): computes kNN if not supplied (`nearest_neighbors`, which uses `NNDescent` with n_neighbors, so n_neighbors includes self), casts `knn_dists` to float32, calls `smooth_knn_dist(knn_dists, float(n_neighbors), local_connectivity=float(local_connectivity))`, builds the sparse matrix from `compute_membership_strengths`, `eliminate_zeros()`, then with `apply_set_operations`:
```
transpose = result.transpose()
prod_matrix = result.multiply(transpose)
result = set_op_mix_ratio * (result + transpose - prod_matrix) + (1.0 - set_op_mix_ratio) * prod_matrix
```
i.e. fuzzy union `A + A^T - A.*A^T` (probabilistic t-conorm) mixed with fuzzy intersection `A.*A^T` (product t-norm); `set_op_mix_ratio = 1.0` is pure union (docstring lines 453-459). `eliminate_zeros()` again afterwards. Defaults: `set_op_mix_ratio=1.0`, `local_connectivity=1.0`.

Matching notes for an independent implementation: use float32 for distances/sigmas/rhos if bit-closeness matters; the column-0 skip assumes the self neighbour is first (with exact kNN from sklearn including the query point, distance 0 first, same layout; duplicates at distance 0 can reorder, so drop self by index rather than position if you want robustness, but note umap itself skips by position).

---

## Compatibility summary

Version = newest release uploaded on or before 2026-09-21 unless noted.

| package | version to pin under cutoff | cp313 manylinux x86_64 wheel | numpy 2.5 ok | verdict |
|---|---|---|---|---|
| umap-learn | 0.5.12 (2026-04-08) | yes (pure py3-none-any) | yes (`numpy>=1.23`, no cap); runs via numba 0.67 | usable; smoke-test against sklearn 1.9 (unverified). 0.6.0 is post-cutoff |
| numba | 0.67.0 (2026-08-11) | yes (manylinux2014/2_17) | yes (`<2.6`; release notes add NumPy 2.5 support) | OK; do not pin 0.66 (numpy<2.5) or 0.68.x (post-cutoff) |
| llvmlite | 0.49.0 (2026-08-11) | yes | n/a | OK (required by numba 0.67) |
| pynndescent | 0.6.0 (2026-01-08) | yes (pure py3-none-any) | yes (no numpy pin; via numba) | OK; 0.7.0 is post-cutoff |
| PyWavelets | 1.10.0 (2026-09-07) | yes (manylinux_2_27/2_28) | yes (`numpy<3,>=1.26.4`) | OK |
| statsmodels | 0.15.0 (2026-08-27) | yes (manylinux_2_27/2_28) | yes (`numpy<3`) | OK; adds `formulaic>=1.1.0` (check); fallback 0.14.6 |
| graspologic-native | 1.3.1 (2026-06-14) | yes (cp39-abi3 manylinux_2_17) | yes (`numpy>=1.24`) | OK; licence in repo says MIT, PyPI metadata empty |
| ptwt | 1.0.1 (2025-09-12) | yes (pure) | yes (unpinned) | OK for torch wavelets; EUPL-1.2 licence to review |
| ssqueezepy | 0.6.6 (2025-08-02) | unverified (wheel type not checked) | via numba 0.67: yes | optional; CWT/synchrosqueezing only |
| scipy.signal.cwt | n/a | n/a | n/a | removed in SciPy 1.15.0; not available |
| openTSNE | 1.0.4 (2025-10-27) | yes (manylinux_2_28 x86_64) | declared `numpy>=1.16.6`; unverified vs 2.5 | not a UMAP substitute |
| torch-geometric | 2.8.1 (2026-07-20) | yes (pure py3-none-any) | yes (`numpy`, unpinned) | usable alone; torch 2.13 support not stated (2.11/2.12 stated); companions optional |
| pyg-lib | 0.9.0 on data.pyg.org only (`+pt213cu130`, abi3) | yes, but not on PyPI | n/a | needs extra index; optional |
| torch-scatter / torch-sparse | none (sdist only on PyPI; no torch 2.13 wheels on data.pyg.org) | no | n/a | not installable under wheels-only |
| dgl | 2.2.1 (2024-05-13) | no (Windows-only wheels on PyPI) | unknown | reject (unmaintained, no Linux/cp313 wheel) |
| minGRU-pytorch | 0.2.1 (2025-03-13) | unverified (likely pure py) | n/a (torch>=2.4, einops>=0.8.0) | optional; reimplement in-repo instead (MIT) |
