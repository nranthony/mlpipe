"""Step 2: score shrec (the version on PYTHONPATH) with the paper's protocol rather than
zero-shift |Spearman| on the full file.

    protocol.py <tag> <mode> <reps> <name>[,<name>...]

mode: series50 -> each repeat fits on a random 50% of the response series, full length
                  (Fig. 2 caption: "random model initializations trained on random
                  subsets of the original time series"; Fig. 7 says "random subsets of
                  available response series")
      window   -> each repeat fits on a random contiguous 2/3 time window, all series
                  (Fig. 10's "random time series subsegments")
      full     -> one fit on everything (reps ignored)
Each fit is scored four ways, and PCA (first component of the z-scored subset) and a
null (a phase-randomised surrogate of shrec's own output, same power spectrum, no
relation to the driver) are scored the same ways:
  zero   |Spearman| at zero shift (what notes.md §1-4 report)
  text   max |Spearman| over delays |d| <= 0.3 T, either direction (paper App. C text)
  repo   1 - spearman_sliding(y_true, y_pred) from benchmarks/benchmark_utils.py:
         y_pred shifted forward by 0 .. 0.7 T, overlap down to 0.3 T
  repo_r the same with the arguments swapped (the call site is not in the repo)
"""
import contextlib
import io
import json
import sys
import time
import warnings

import numpy as np
from scipy.stats import rankdata

D = "/home/user/shrec/benchmarks/data/"
def sp(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra @ ra) * (rb @ rb))
    return 0.0 if den == 0 else abs(float(ra @ rb / den))


def repo_sliding(y_true, y_pred, padding=0.3):
    # benchmark_utils.sliding_score + spearman_sliding, verbatim logic
    n = min(len(y_true), len(y_pred))
    pad = int(padding * n)
    y_true, y_pred = y_true[:n], y_pred[:n]
    return max(sp(y_true[: len(y_pred[i:])], y_pred[i:]) for i in range(0, n - pad))


def text_lag(y_true, y_pred, frac=0.3):
    n = len(y_true)
    best = 0.0
    for d in range(-int(frac * n), int(frac * n) + 1):
        a, b = (y_true[: n - d], y_pred[d:]) if d >= 0 else (y_true[-d:], y_pred[: n + d])
        best = max(best, sp(a, b))
    return best


def scores(y, v):
    return {"zero": sp(y, v), "text": text_lag(y, v), "repo": repo_sliding(y, v), "repo_r": repo_sliding(v, y)}


def surrogate(v, rng):
    f = np.fft.rfft(v - v.mean())
    ph = rng.uniform(0, 2 * np.pi, len(f))
    ph[0] = 0
    return np.fft.irfft(np.abs(f) * np.exp(1j * ph), n=len(v))


def fit(X, seed):
    from shrec.models import RecurrenceManifold

    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        m = RecurrenceManifold(random_state=seed)
        m.fit(X)
    return np.asarray(m.labels_, float).reshape(len(X), -1)[:, 0]


def main(tag, mode, reps, names):
    for name in names:
        base, suffix = (name[:-4], "_val") if name.endswith("_val") else (name, "")
        X0 = np.asarray(np.load(D + f"{base}_data{suffix}.npy", allow_pickle=True), float)
        y0 = np.asarray(np.load(D + f"{base}_driver{suffix}.npy", allow_pickle=True), float).reshape(len(X0), -1)[:, 0]
        X0 = X0[:, np.isfinite(X0).all(0) & (X0.std(0) > 0)]
        T, N = X0.shape
        for r in range(1 if mode == "full" else reps):
            rng = np.random.default_rng(1000 + r)
            X, y = X0, y0
            if mode == "series50":
                X = X0[:, np.sort(rng.choice(N, max(2, N // 2), replace=False))]
            elif mode == "window":
                w = (2 * T) // 3
                s = int(rng.integers(0, T - w + 1))
                X, y = X0[s : s + w], y0[s : s + w]
            t0 = time.time()
            try:
                v = fit(X, r)
            except Exception as exc:  # noqa: BLE001
                print(json.dumps({"tag": tag, "data": name, "mode": mode, "rep": r, "error": str(exc)[:160]}), flush=True)
                continue
            secs = round(time.time() - t0)
            Z = (X - X.mean(0)) / X.std(0)
            pca = np.linalg.svd(Z, full_matrices=False)[0][:, 0]
            row = {"tag": tag, "data": name, "mode": mode, "rep": r, "T": len(X), "N": X.shape[1], "s": secs,
                   "shrec": scores(y, v), "pca": scores(y, pca), "null": scores(y, surrogate(v, rng))}
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","))
