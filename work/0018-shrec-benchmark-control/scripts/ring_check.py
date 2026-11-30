"""Periodic driver -> ring-shaped recurrence graph -> near-degenerate Laplacian pair?
Today's code (PYTHONPATH=shrec/src). Prints the 2nd-5th Laplacian eigenvalues and the
|Spearman| (zero shift) of eigenvectors 2 and 3 and of the best phase mix of the pair."""
import sys
import warnings

import numpy as np
import scipy.linalg

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from protocol import D, sp  # noqa: E402
from shrec import RecurrenceManifold  # noqa: E402

for name in sys.argv[1:]:
    base, suffix = (name[:-4], "_val") if name.endswith("_val") else (name, "")
    X = np.asarray(np.load(D + f"{base}_data{suffix}.npy", allow_pickle=True), float)
    y = np.asarray(np.load(D + f"{base}_driver{suffix}.npy", allow_pickle=True), float).reshape(len(X), -1)[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = RecurrenceManifold(store_adjacency_matrix=True).fit(X)
    A = np.asarray(m.adjacency_matrix)
    L = np.diag(A.sum(1)) - A
    w, V = scipy.linalg.eigh(L, subset_by_index=[0, 4])
    mix = max(sp(y, np.cos(a) * V[:, 1] + np.sin(a) * V[:, 2]) for a in np.linspace(0, np.pi, 181))
    print(f"{name}: eigenvalues 2-5 {np.round(w[1:5], 4).tolist()}  ratio l3/l2 {w[2] / w[1]:.3f}  "
          f"|rho| v2 {sp(y, V[:, 1]):.2f}  v3 {sp(y, V[:, 2]):.2f}  best phase mix of v2,v3 {mix:.2f}  "
          f"labels_ {sp(y, np.asarray(m.labels_)):.2f}", flush=True)
