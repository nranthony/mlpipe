"""TorchMLPBackend — the port proof (DESIGN.md block 8, cycle 8).

Tensors, DataLoaders, and device placement live ENTIRELY inside this adapter;
the port surface is polars/numpy only. Centralized VRAM guard:
any config whose estimated footprint exceeds the budget fails before training.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import polars as pl

DEFAULTS = {
    "hidden": [256, 128],
    "dropout": 0.1,
    "lr": 1e-3,
    "epochs": 3,
    "batch_size": 4096,
    "seed": 42,
    "vram_budget_gb": 12.0,
}


def estimate_vram_gb(n_features: int, hidden: list[int], batch_size: int) -> float:
    widths = [n_features, *hidden, 1]
    params = sum(a * b + b for a, b in itertools.pairwise(widths))
    activations = batch_size * sum(widths)
    # fp32 weights + grads + Adam moments (4x params); activations x2 (fwd+bwd)
    return (params * 4 * 4 + activations * 4 * 2) / 2**30


def check_complete(X: pl.DataFrame, where: str) -> None:
    """Refuse nulls and NaN: one of either turns the MLP's loss, and every
    prediction, into NaN. Counted with polars (NaN only on float columns), so an
    int8 frame is never copied to float just to look."""
    nulls = dict(zip(X.columns, X.null_count().row(0), strict=True)) if X.width else {}
    floats = [c for c, dtype in X.schema.items() if dtype.is_float()]
    nans = dict(zip(floats, X.select(pl.col(floats).is_nan().sum()).row(0), strict=True)) if floats else {}
    bad = sorted(c for c in X.columns if nulls.get(c) or nans.get(c))
    if bad:
        raise ValueError(
            f"torch_mlp {where}: {sum(nulls.values())} null and {sum(nans.values())} NaN "
            f"values in {len(bad)} feature column(s), e.g. {bad[:5]}. The MLP cannot use "
            "missing values: fill them in the cleaning step (LightGBM handles nulls itself)"
        )


class TorchMLPBackend:
    def __init__(self) -> None:
        self._model = None
        self._params: dict[str, Any] = {}

    def _build(self, n_features: int, p: dict[str, Any]):
        import torch

        layers: list[Any] = []
        widths = [n_features, *p["hidden"]]
        for a, b in itertools.pairwise(widths):
            layers += [torch.nn.Linear(a, b), torch.nn.ReLU(), torch.nn.Dropout(p["dropout"])]
        layers.append(torch.nn.Linear(widths[-1], 1))
        return torch.nn.Sequential(*layers)

    def fit(
        self,
        X: pl.DataFrame,
        y: np.ndarray,
        params: dict[str, Any],
        eval_set: tuple[pl.DataFrame, np.ndarray] | None = None,
    ) -> None:
        import torch

        check_complete(X, "fit")
        if eval_set is not None:
            check_complete(eval_set[0], "fit eval set")
        p = {**DEFAULTS, **params}
        self._history: dict[str, list[float]] = {"train_mse": []}
        if eval_set is not None:
            self._history["valid_mse"] = []
        self._params = p
        estimate = estimate_vram_gb(X.width, p["hidden"], p["batch_size"])
        if estimate > p["vram_budget_gb"]:
            raise MemoryError(
                f"config would need ~{estimate:.1f} GiB VRAM, budget is "
                f"{p['vram_budget_gb']} GiB — shrink hidden/batch_size"
            )
        torch.manual_seed(p["seed"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = self._build(X.width, p).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"])
        # keep the CPU tensor in the source dtype (e.g. int8 features);
        # cast per batch on the device so RAM never holds a float32 full matrix
        features = torch.from_numpy(np.ascontiguousarray(X.to_numpy()))
        target = torch.from_numpy(y.astype(np.float32)).unsqueeze(1)
        n = len(target)
        for _ in range(p["epochs"]):
            model.train()
            perm = torch.randperm(n)
            total = 0.0
            for start in range(0, n, p["batch_size"]):
                idx = perm[start : start + p["batch_size"]]
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(
                    model(features[idx].to(device).float()), target[idx].to(device)
                )
                loss.backward()
                optimizer.step()
                total += loss.detach().item() * len(idx)
            self._history["train_mse"].append(total / n)  # mean over the epoch's batches
            if eval_set is not None:
                self._model = model.eval()
                pred = self.predict(eval_set[0])
                self._history["valid_mse"].append(float(np.mean((pred - eval_set[1]) ** 2)))
                model = self._model.to(device)
        self._model = model.eval().cpu()  # stored on CPU: picklable, portable

    def _forward(self, module, X: pl.DataFrame, where: str) -> np.ndarray:
        """`module` over `X` in batches, no grad: the source dtype stays on the
        CPU and each batch is cast on the device, as in fit."""
        import torch

        check_complete(X, where)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        module.eval().to(device)  # shares the model's layers: moves them too
        features = torch.from_numpy(np.ascontiguousarray(X.to_numpy()))
        outs = []
        with torch.no_grad():
            for start in range(0, len(features), 65536):
                outs.append(module(features[start : start + 65536].to(device).float()).cpu())
        module.cpu()
        return torch.cat(outs).numpy()

    def predict(self, X: pl.DataFrame) -> np.ndarray:
        return self._forward(self._model, X, "predict").squeeze(1)

    def embed(self, X: pl.DataFrame) -> np.ndarray:
        """Last hidden layer's activations (after its ReLU; dropout is off in eval),
        rows x hidden[-1], float32. With no hidden layers it is the input itself."""
        return self._forward(self._model[:-1], X, "embed").astype(np.float32, copy=False)

    def history(self) -> dict[str, list[float]]:
        return {k: list(v) for k, v in getattr(self, "_history", {}).items()}

    def feature_importance(self) -> dict[str, float] | None:
        return None  # no cheap, honest gain for an MLP
