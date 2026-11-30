"""Is the true driver (nearly) one of the Lorenz response columns?"""
import numpy as np
from scipy.stats import spearmanr

D = "/workspace/shrec/benchmarks/data/"
for name in ("lorenz", "ecg", "gene", "eco", "fluid", "monkey"):
    X = np.asarray(np.load(D + f"{name}_data.npy", allow_pickle=True), float)
    y = np.asarray(np.load(D + f"{name}_driver.npy", allow_pickle=True), float).reshape(len(X), -1)[:, 0]
    live = X.std(0) > 0
    r = np.array([abs(spearmanr(X[:, j], y).correlation) if live[j] else 0.0 for j in range(X.shape[1])])
    print(f"{name:7s} series {X.shape[1]:4d} constant {int((~live).sum()):3d}  best single series |rho| {r.max():.3f}"
          f"  median {np.median(r[live]):.3f}  series above 0.9: {int((r > 0.9).sum())}")
