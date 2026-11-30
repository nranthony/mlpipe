"""Why does a lag-maximised score differ so much from zero shift?
For each data file: dominant period of the driver and of shrec's output, the delay that
wins, and the same lag-maximising scores for driver-blind signals:
  sine@driver-period  a pure sinusoid at the driver's dominant frequency, random phase
  best/median series  each raw response series used as the "reconstruction"
  ar1                 AR(1) noise with the lag-1 autocorrelation of shrec's output
shrec version from PYTHONPATH.  Usage: fluid_check.py <name> [<name> ...]"""
import contextlib
import io
import json
import sys
import warnings

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from protocol import D, repo_sliding, sp, text_lag  # noqa: E402


def period(v):
    f = np.abs(np.fft.rfft(v - v.mean()))
    k = int(np.argmax(f[1:]) + 1)
    return len(v) / k


def best_lag(y, v, frac=0.3):
    n = len(y)
    best, arg = 0.0, 0
    for d in range(-int(frac * n), int(frac * n) + 1):
        a, b = (y[: n - d], v[d:]) if d >= 0 else (y[-d:], v[: n + d])
        s = sp(a, b)
        if s > best:
            best, arg = s, d
    return arg


def three(y, v):
    return {"zero": round(sp(y, v), 2), "text": round(text_lag(y, v), 2), "repo": round(repo_sliding(y, v), 2)}


from shrec.models import RecurrenceManifold  # noqa: E402

for name in sys.argv[1:]:
    base, suffix = (name[:-4], "_val") if name.endswith("_val") else (name, "")
    X = np.asarray(np.load(D + f"{base}_data{suffix}.npy", allow_pickle=True), float)
    y = np.asarray(np.load(D + f"{base}_driver{suffix}.npy", allow_pickle=True), float).reshape(len(X), -1)[:, 0]
    X = X[:, np.isfinite(X).all(0) & (X.std(0) > 0)]
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        m = RecurrenceManifold(random_state=0)
        m.fit(X)
    v = np.asarray(m.labels_, float).reshape(len(X), -1)[:, 0]
    rng = np.random.default_rng(0)
    T = len(y)
    py = period(y)
    sine = [np.sin(2 * np.pi * np.arange(T) / py + rng.uniform(0, 2 * np.pi)) for _ in range(5)]
    vv = (v - v.mean()) / v.std()
    phi = float(np.corrcoef(vv[:-1], vv[1:])[0, 1])
    ar = []
    for _ in range(5):
        e = rng.standard_normal(T)
        a = np.empty(T)
        a[0] = e[0]
        for t in range(1, T):
            a[t] = phi * a[t - 1] + np.sqrt(1 - phi**2) * e[t]
        ar.append(a)
    series = [three(y, X[:, j]) for j in range(X.shape[1])]
    out = {
        "data": name, "T": T, "N": X.shape[1],
        "driver_period": round(py, 1), "shrec_period": round(period(v), 1),
        "shrec_best_lag": best_lag(y, v), "shrec": three(y, v),
        "sine@driver-period (mean of 5)": {k: round(np.mean([three(y, s)[k] for s in sine]), 2) for k in ("zero", "text", "repo")},
        "ar1 (mean of 5)": {k: round(np.mean([three(y, s)[k] for s in ar]), 2) for k in ("zero", "text", "repo")},
        "series best": {k: max(s[k] for s in series) for k in ("zero", "text", "repo")},
        "series median": {k: float(np.median([s[k] for s in series])) for k in ("zero", "text", "repo")},
    }
    print(json.dumps(out), flush=True)
