"""Control check: is shrec's poor showing the method, my adapter, or the refactor?

Run once per shrec version (which one is importable is set by PYTHONPATH):
    control.py orig     -> the original author's last commit (d5e4737, 2024-10-17)
    control.py current  -> /workspace/shrec/src as it is today
Same data, same series, same score (|Spearman| with the true driver, zero shift).
"""
import json
import sys
import time
import warnings

import numpy as np
from scipy.stats import spearmanr

which = sys.argv[1]
D = "/workspace/shrec/benchmarks/data/"


def rho(a, b):
    return float(abs(spearmanr(np.asarray(a).ravel(), b).correlation))


def pick(n, k):
    return np.arange(n) if k >= n else np.unique(np.linspace(0, n - 1, k).round().astype(int))


def quickstart(T=400, n=16, coupling=0.4, noise=0.03, seed=0):
    """The synthetic ensemble of the current repo's examples/quickstart.py: a positive
    control, where the method is known to work."""
    rng = np.random.default_rng(seed)
    z = 0.5 + 0.4 * np.sin(2 * np.pi * np.arange(T) / 90.0)
    r = rng.uniform(3.7, 3.9, size=n)
    X = np.empty((T, n))
    for k in range(n):
        x = np.empty(T)
        x[0] = rng.uniform(0.1, 0.9)
        for t in range(T - 1):
            x[t + 1] = np.clip(r[k] * x[t] * (1 - x[t]) + coupling * z[t], 0.0, 1.0)
        X[:, k] = x + noise * rng.standard_normal(T)
    return X, z


def load(name):
    if name == "quickstart":
        return quickstart()
    base, suffix = (name[:-4], "_val") if name.endswith("_val") else (name, "")
    X = np.asarray(np.load(D + f"{base}_data{suffix}.npy", allow_pickle=True), float)
    y = np.asarray(np.load(D + f"{base}_driver{suffix}.npy", allow_pickle=True), float).reshape(len(X), -1)[:, 0]
    X = X[:, X.std(0) > 0]
    return X[:, pick(X.shape[1], 48)], y


def svd2(A):
    """The original readout: the second right singular vector of the affinity."""
    from sklearn.decomposition import TruncatedSVD

    svd = TruncatedSVD(n_components=2, random_state=0)
    svd.fit(A)
    return svd.components_.T[:, 1]


def fiedler(A):
    import scipy.linalg

    L = np.diag(A.sum(1)) - A
    return scipy.linalg.eigh(L, subset_by_index=[1, 1])[1][:, 0]


out = {}
for name in ("quickstart", "eco", "ecg", "ecg_val", "gene", "fluid", "monkey"):
    X, y = load(name)
    z = (X - X.mean(0)) / X.std(0)
    row = {"T": len(X), "N": X.shape[1], "pca": rho(np.linalg.svd(z, full_matrices=False)[0][:, 0], y)}
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if which == "orig":
            from shrec.models import RecurrenceManifold

            m = RecurrenceManifold(store_adjacency_matrix=True)
            m.fit(X)
            row["orig default (exp kernel + SVD2)"] = rho(m.labels_, y)
            A = np.asarray(m.adjacency_matrix)
            row["orig affinity + Fiedler"] = rho(fiedler(A), y)
        else:
            from shrec import RecurrenceManifold, ShrecPipeline
            from shrec.reconstruct import FiedlerReconstructor
            from shrec.recurrence.connectivity import ExpKernelConnectivity

            m = RecurrenceManifold(store_adjacency_matrix=True).fit(X)
            row["current default (simplicial + Fiedler)"] = rho(m.labels_, y)
            row["current simplicial + SVD2"] = rho(svd2(np.asarray(m.adjacency_matrix)), y)
            e = ShrecPipeline(connectivity=ExpKernelConnectivity(sparsify=False),
                              reconstructor=FiedlerReconstructor(), store_adjacency_matrix=True).fit(X)
            row["current exp kernel + Fiedler"] = rho(e.labels_, y)
            row["current exp kernel + SVD2"] = rho(svd2(np.asarray(e.adjacency_matrix)), y)
    row["seconds"] = round(time.time() - t0)
    out[name] = row
    print(name, json.dumps(row), flush=True)
json.dump(out, open(f"/root/.cache/mlpipe-scratch/bench/control_{which}.json", "w"), indent=1)
