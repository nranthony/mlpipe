"""Node models over a graph (work/0016 G2): GraphSAGE (message passing) and
ChebNet (a spectral filter), in plain torch with sparse matrices.

They do not fit the row-tabular ModelBackend port: a node's prediction needs its
neighbours, so they offer the `fit_graph` capability instead and are trained by
`mlpipe.steps.graph_train.GraphTrainStep`:

    fit_graph(X, y, edges, train_idx, params, eval_idx=None)
    predict_graph() -> (n,)         every node, from the fitted model
    embed_graph() -> (n, hidden)    the last hidden layer
    history() -> {"train_mse": [...], "valid_mse": [...]}

Port types only: X a polars frame (one row per node), y and the index arrays
numpy, edges a polars frame (`source`, `target`, optional `weight`; made
symmetric). Training is full-batch and TRANSDUCTIVE: every node's features (and,
with `node_features=false`, a learned vector per node) take part in the forward
pass, but the loss reads `y[train_idx]` only; no other label is ever read, except
`y[eval_idx]` to record the validation curve after each epoch (never to steer
training). The target is standardised with the train nodes' mean and spread, the
features with the train nodes' statistics.

- GraphSAGE: per layer h' = relu(W [h ; P h]) with P the row-normalised weight
  matrix (the weighted mean of the neighbours), concatenated with the node's own
  state.
- ChebNet: per layer h' = relu(W [T_0(L~) h ; ... ; T_{K-1}(L~) h]) with
  L~ = 2 L / lambda_max - I, L = I - D^-1/2 W D^-1/2 and T_k the Chebyshev
  polynomials (lambda_max = 2 by default, as torch_geometric's ChebConv).

Params: hidden, layers, dropout, lr, weight_decay, epochs, seed, node_features,
K (cheb), lambda_max (cheb), device ("cpu" | "cuda" | "auto"), vram_budget_gb.
torch is imported inside the methods; the fitted state is numpy (weights,
predictions, embeddings), so the pickled backend loads without torch.
"""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp

DEFAULTS: dict[str, Any] = {
    "hidden": 32,
    "layers": 2,
    "dropout": 0.0,
    "lr": 0.01,
    "weight_decay": 5e-4,
    "epochs": 200,
    "seed": 0,
    "node_features": True,  # false: a learned embedding per node, no feature column used
    "K": 3,  # Chebyshev order (cheb only)
    "lambda_max": 2.0,  # cheb only
    "device": "cpu",  # small graphs train faster on the CPU, and CPU sparse ops are deterministic
    "threads": None,  # CPU threads during fit (restored after); None: torch's default
    "vram_budget_gb": 12.0,
}


def estimate_vram_gb(n: int, nnz: int, d_in: int, hidden: int, layers: int, width: int) -> float:
    """Weights + grads + Adam moments (x4), activations kept for backward (x2),
    the sparse operator (index pairs and values)."""
    params, d = 0, d_in
    for _ in range(layers):
        params += width * d * hidden + hidden
        d = hidden
    params += hidden + 1
    activations = n * (width * max(d_in, hidden) + hidden) * layers
    return (params * 4 * 4 + activations * 4 * 2 + nnz * (16 + 4)) / 2**30


def symmetric_adjacency(edges: pl.DataFrame, n: int) -> sp.csr_matrix:
    for c in ("source", "target"):
        if c not in edges.columns:
            raise ValueError(f"graph backend: edges have no {c!r} column: {edges.columns}")
    src, dst = edges["source"].to_numpy(), edges["target"].to_numpy()
    if len(src) and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n):
        raise ValueError(f"graph backend: edges index nodes outside 0..{n - 1}")
    w = edges["weight"].to_numpy().astype(np.float64) if "weight" in edges.columns else np.ones(len(src))
    a = sp.csr_matrix((w, (src, dst)), shape=(n, n))
    a = a.maximum(a.T).tocsr()
    a = (a - sp.diags(a.diagonal())).tocsr()
    a.eliminate_zeros()
    return a


@contextlib.contextmanager
def cpu_threads(torch, threads: int | None):
    """torch's intra-op thread count for the block, restored after: a tiny graph
    trains several times faster on one thread than on many."""
    before = torch.get_num_threads()
    if threads:
        torch.set_num_threads(int(threads))
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _inv(v: np.ndarray, power: float) -> np.ndarray:
    return np.where(v > 0, np.where(v > 0, v, 1.0) ** -power, 0.0)


def check_features(X: pl.DataFrame) -> np.ndarray:
    m = X.cast(pl.Float64).to_numpy() if X.width else np.zeros((X.height, 0))
    bad = [c for c, k in zip(X.columns, np.isnan(m).sum(axis=0), strict=True) if k]
    if bad:
        raise ValueError(f"graph backend: nulls/NaN in feature columns {bad[:5]}; fill them upstream")
    return m


class _GraphBackend:
    """Shared training loop; subclasses give the propagation operator and its width."""

    kind = "graph"
    width = 2  # how many propagated copies of h one layer concatenates

    def __init__(self) -> None:
        self._params: dict[str, Any] = {}
        self._history: dict[str, list[float]] = {}

    # ---- the plain port: refused, with a pointer
    def fit(self, X: pl.DataFrame, y: np.ndarray, params: dict[str, Any]) -> None:
        raise TypeError(f"{type(self).__name__} is a node model: it needs the graph, which the "
                        "row-tabular fit(X, y) cannot carry. Train it with "
                        "mlpipe.steps.graph_train.GraphTrainStep (step `graph_train`)")

    def predict(self, X: pl.DataFrame) -> np.ndarray:
        raise TypeError(f"{type(self).__name__} is transductive: it predicts the nodes of the "
                        "graph it was fitted on (predict_graph()), not new rows")

    # ---- subclass hooks
    def _operator(self, a: sp.csr_matrix, p: dict[str, Any]) -> sp.csr_matrix:
        raise NotImplementedError

    def _propagate(self, op, h, p: dict[str, Any]):
        raise NotImplementedError

    def _width(self, p: dict[str, Any]) -> int:
        return self.width

    # ---- the capability
    def fit_graph(self, X: pl.DataFrame, y: np.ndarray, edges: pl.DataFrame,
                  train_idx: np.ndarray, params: dict[str, Any],
                  eval_idx: np.ndarray | None = None) -> None:
        import torch

        p = {**DEFAULTS, **params}
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"{self.kind}: unknown params {sorted(unknown)}; known: {sorted(DEFAULTS)}")
        self._params = p
        n = X.height
        train_idx = np.asarray(train_idx, dtype=np.int64)
        if not len(train_idx):
            raise ValueError(f"{self.kind}: no train nodes")
        y_train = np.asarray(y, dtype=np.float64)[train_idx]  # the only labels the loss sees
        if not np.isfinite(y_train).all():
            raise ValueError(f"{self.kind}: the target is null/NaN on "
                             f"{int((~np.isfinite(y_train)).sum())} train nodes")
        y_eval = None if eval_idx is None else np.asarray(y, dtype=np.float64)[np.asarray(eval_idx)]
        a = symmetric_adjacency(edges, n)
        op = self._operator(a, p).tocoo()

        if p["node_features"]:
            feats = check_features(X)
            if not feats.shape[1]:
                raise ValueError(f"{self.kind}: node_features=true but the table has no feature column")
            mu, sd = feats[train_idx].mean(axis=0), feats[train_idx].std(axis=0)
            feats = (feats - mu) / np.where(sd > 0, sd, 1.0)
            d_in = feats.shape[1]
        else:
            feats, d_in = None, p["hidden"]
        width = self._width(p)
        estimate = estimate_vram_gb(n, op.nnz, d_in, p["hidden"], p["layers"], width)
        if estimate > p["vram_budget_gb"]:
            raise MemoryError(f"{self.kind}: config would need ~{estimate:.1f} GiB, budget is "
                              f"{p['vram_budget_gb']} GiB; shrink hidden/layers or the graph")
        device = ("cuda" if torch.cuda.is_available() else "cpu") if p["device"] == "auto" else p["device"]

        # fork_rng: seeding here must not seed whatever torch code runs next in the process
        with cpu_threads(torch, p["threads"]), torch.random.fork_rng():
            torch.manual_seed(p["seed"])
            y_mu, y_sd = float(y_train.mean()), float(y_train.std()) or 1.0
            target = torch.tensor((y_train - y_mu) / y_sd, dtype=torch.float32, device=device)
            tr = torch.from_numpy(train_idx).to(device)
            operator = torch.sparse_coo_tensor(
                np.vstack([op.row, op.col]), op.data.astype(np.float32), (n, n),
                check_invariants=True).coalesce().to(device)
            layers = torch.nn.ModuleList()
            d = d_in
            for _ in range(p["layers"]):
                layers.append(torch.nn.Linear(width * d, p["hidden"]))
                d = p["hidden"]
            head = torch.nn.Linear(d, 1)
            drop = torch.nn.Dropout(p["dropout"])  # in the dict, so eval() switches it off
            modules = torch.nn.ModuleDict({"layers": layers, "head": head, "drop": drop})
            if feats is None:
                modules["node"] = torch.nn.Embedding(n, d_in)
                x0 = None
            else:
                x0 = torch.tensor(feats, dtype=torch.float32, device=device)
            modules.to(device)

            def forward():
                h = modules["node"].weight if x0 is None else x0
                for layer in layers:
                    h = drop(torch.relu(layer(self._propagate(operator, h, p))))
                return head(h).squeeze(1), h

            optimizer = torch.optim.Adam(modules.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
            self._history = {"train_mse": [], **({"valid_mse": []} if y_eval is not None else {})}
            for _ in range(p["epochs"]):
                modules.train()
                optimizer.zero_grad()
                out, _ = forward()
                loss = torch.nn.functional.mse_loss(out[tr], target)
                loss.backward()
                optimizer.step()
                self._history["train_mse"].append(float(loss.detach()) * y_sd ** 2)
                if y_eval is not None:
                    modules.eval()
                    with torch.no_grad():
                        pred = forward()[0][torch.as_tensor(np.asarray(eval_idx), device=device)]
                    pred = pred.cpu().numpy().astype(np.float64) * y_sd + y_mu
                    self._history["valid_mse"].append(float(np.mean((pred - y_eval) ** 2)))
            modules.eval()
            with torch.no_grad():
                out, h = forward()
            self._pred = (out.cpu().numpy().astype(np.float64) * y_sd + y_mu).astype(np.float32)
            self._embedding = h.cpu().numpy().astype(np.float32)
            # numpy, not tensors: the pickled backend loads without torch
            self._weights = {k: v.detach().cpu().numpy() for k, v in modules.state_dict().items()}
            self._n = n

    def predict_graph(self) -> np.ndarray:
        return self._pred.copy()

    def embed_graph(self) -> np.ndarray:
        return self._embedding.copy()

    def history(self) -> dict[str, list[float]]:
        return {k: list(v) for k, v in self._history.items()}

    def feature_importance(self) -> dict[str, float] | None:
        return None


class GraphSageBackend(_GraphBackend):
    """GraphSAGE, mean aggregator weighted by edge weight (Hamilton et al. 2017)."""

    kind = "graph_sage"
    width = 2

    def _operator(self, a, p):
        return sp.diags(_inv(np.asarray(a.sum(axis=1)).ravel(), 1.0)) @ a  # row-normalised

    def _propagate(self, op, h, p):
        import torch

        return torch.cat([h, torch.sparse.mm(op, h)], dim=1)


class GraphChebBackend(_GraphBackend):
    """ChebNet (Defferrard et al. 2016): an order-K Chebyshev filter of the scaled
    normalised Laplacian."""

    kind = "graph_cheb"

    def _width(self, p):
        if int(p["K"]) < 1:
            raise ValueError("graph_cheb: K must be >= 1")
        return int(p["K"])

    def _operator(self, a, p):
        inv_sqrt = sp.diags(_inv(np.asarray(a.sum(axis=1)).ravel(), 0.5))
        lap = sp.identity(a.shape[0], format="csr") - inv_sqrt @ a @ inv_sqrt
        return (2.0 / p["lambda_max"]) * lap - sp.identity(a.shape[0], format="csr")

    def _propagate(self, op, h, p):
        import torch

        terms = [h]
        if p["K"] > 1:
            terms.append(torch.sparse.mm(op, h))
        for _ in range(2, int(p["K"])):
            terms.append(2 * torch.sparse.mm(op, terms[-1]) - terms[-2])
        return torch.cat(terms, dim=1)
