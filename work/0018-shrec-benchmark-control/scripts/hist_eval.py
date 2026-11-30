"""Score one historical shrec version (on PYTHONPATH) on eco and fluid, defaults, all series."""
import json
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr

D = "/workspace/shrec/benchmarks/data/"
out = {"commit": sys.argv[1]}
# old versions import names that have since moved inside scipy/numpy: alias them so the
# historical code runs unchanged against today's libraries
import scipy.signal
import scipy.signal.windows

for _name in ("blackmanharris", "hann", "gaussian"):
    if not hasattr(scipy.signal, _name):
        setattr(scipy.signal, _name, getattr(scipy.signal.windows, _name))
for _name, _target in (("float", float), ("int", int), ("bool", bool), ("object", object)):
    if not hasattr(np, _name):
        setattr(np, _name, _target)

# numpy renamed percentile's `interpolation` keyword to `method`
_percentile = np.percentile


def _compat_percentile(*args, interpolation=None, **kwargs):
    if interpolation is not None:
        kwargs["method"] = interpolation
    return _percentile(*args, **kwargs)


np.percentile = _compat_percentile

# older versions import scanpy at the top of the module (not installed here). A stand-in
# that fails loudly if anything actually uses it, so a score never silently depends on it.
import types


class _Missing(types.ModuleType):
    def __getattr__(self, name):
        raise RuntimeError(f"scanpy.{name} was called: this version needs scanpy to run")


sys.modules.setdefault("scanpy", _Missing("scanpy"))

try:
    from shrec.models import RecurrenceManifold
except Exception as exc:  # noqa: BLE001
    print(json.dumps({**out, "error": f"import: {type(exc).__name__}: {exc}"[:200]}))
    raise SystemExit(0)
for name in sys.argv[2:]:
    X = np.asarray(np.load(D + f"{name}_data.npy", allow_pickle=True), float)
    y = np.asarray(np.load(D + f"{name}_driver.npy", allow_pickle=True), float).reshape(len(X), -1)[:, 0]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = RecurrenceManifold(random_state=0)
            m.fit(X)
        v = np.asarray(m.labels_, float).reshape(len(X), -1)[:, 0]
        out[name] = round(float(abs(spearmanr(v, y).correlation)), 3)
    except Exception as exc:  # noqa: BLE001
        out[name] = f"{type(exc).__name__}: {exc}"[:120]
print(json.dumps(out))
