"""Score each historical version of the plankton (eco) data file with one shrec version
(the one on PYTHONPATH). Files were extracted from git history into ./ecohist/<commit>/."""
import glob
import os
import sys
import warnings

import numpy as np
from scipy.stats import spearmanr

from shrec.models import RecurrenceManifold

for d in sorted(glob.glob("/root/.cache/mlpipe-scratch/bench/ecohist/*")):
    X = np.asarray(np.load(d + "/eco_data.npy", allow_pickle=True), float)
    y = np.asarray(np.load(d + "/eco_driver.npy", allow_pickle=True), float).reshape(len(X), -1)[:, 0]
    ok = np.isfinite(X).all(0) & (X.std(0) > 0)
    Xc = X[:, ok]
    pca = np.linalg.svd((Xc - Xc.mean(0)) / Xc.std(0), full_matrices=False)[0][:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = RecurrenceManifold(random_state=0)
        m.fit(Xc)
    v = np.asarray(m.labels_, float).reshape(len(Xc), -1)[:, 0]
    single = max(abs(spearmanr(Xc[:, j], y).correlation) for j in range(Xc.shape[1]))
    print(f"{sys.argv[1]:8s} data@{os.path.basename(d)}: shape {X.shape} nan-cols {int((~ok).sum())}"
          f"  shrec {abs(spearmanr(v, y).correlation):.3f}  pca {abs(spearmanr(pca, y).correlation):.3f}"
          f"  best single series {single:.3f}")
