"""Score one historical shrec version (on PYTHONPATH) with late-2022 libraries
(the `env2022` venv: Python 3.10, numpy 1.23.5, scipy 1.9.3, scikit-learn 1.1.3,
scanpy 1.9.1, anndata 0.8.0; `uv pip install --exclude-newer 2022-12-01`). No shims:
the historical code runs unchanged, scanpy included.

    hist2022_eval.py <commit> <label>=<dir> ...
each <dir> holds <name>_data.npy / <name>_driver.npy, <name> = the label's prefix
(eco or fluid). Defaults, all non-constant series, |Spearman| at zero shift.
"""
import contextlib
import io
import json
import sys
import time
import warnings

import numpy as np
from scipy.stats import spearmanr

out = {"commit": sys.argv[1]}
try:
    from shrec.models import RecurrenceManifold
except Exception as exc:  # noqa: BLE001
    print(json.dumps({**out, "error": f"import: {type(exc).__name__}: {exc}"[:200]}))
    raise SystemExit(0)
for spec in sys.argv[2:]:
    label, d = spec.split("=")
    name = label.split("@")[0]
    X = np.asarray(np.load(f"{d}/{name}_data.npy", allow_pickle=True), float)
    y = np.asarray(np.load(f"{d}/{name}_driver.npy", allow_pickle=True), float).reshape(len(X), -1)[:, 0]
    X = X[:, np.isfinite(X).all(0) & (X.std(0) > 0)]
    t0 = time.time()
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            m = RecurrenceManifold(random_state=0)
            m.fit(X)
        v = np.asarray(m.labels_, float).reshape(len(X), -1)[:, 0]
        out[label] = round(float(abs(spearmanr(v, y).correlation)), 3)
    except Exception as exc:  # noqa: BLE001
        out[label] = f"{type(exc).__name__}: {exc}"[:160]
    out[label + "_s"] = round(time.time() - t0)
print(json.dumps(out), flush=True)
