"""MinGRUBackend — a minimal GRU over window rows (work/0016, kind `mingru`).

minGRU (Feng et al. 2024, "Were RNNs All We Needed?"): the gate and the candidate
depend on the input only, never on the previous state,

    z_t = sigmoid(W_z x_t),   h~_t = W_h x_t,   h_t = (1 - z_t) * h_{t-1} + z_t * h~_t,

so the recurrence is linear in h and can be evaluated for every t at once. Layers
are stacked (each reads the previous layer's state sequence); a linear head reads
the last layer's final state. h_0 = 0.

Two evaluations of the same recurrence, which agree to float precision (tested):

- `sequential`: the loop above, step by step. The reference.
- `parallel`: h_t = sum_{s<=t} exp(A_t - A_s) * z_s * h~_s with A_t = sum_{r<=t}
  log(1 - z_r), the cumulative decay in log space. Every exponent is <= 0, so it
  is stable for any sign of h~ (the paper's log-space scan needs h~ > 0 and an
  extra activation). Memory is O(seq_len^2) per row and channel, which is fine for
  windows (tens of steps), not for a sequence of thousands. Used for training.

Rows arrive through the normal port as lag columns (`backends/sequence.py`):
`layout` derives (seq_len, channels) from the names, so TrainStep, ScoreStep and
EmbedStep work unchanged. Inputs are standardised per channel and the target as
a whole with the fit rows' statistics, stored in the backend. torch is imported
inside functions only; the fitted network is stored on the CPU and is built from
torch's own module classes, so the backend pickles without a custom class.

Capabilities beyond the port: `history`, `feature_importance` (None),
`embed(X)` (final state of the last layer), `latent(X, layer)`, `saliency(X)`.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import numpy as np
import polars as pl

from mlpipe.backends.sequence import to_array

DEFAULTS: dict[str, Any] = {
    "hidden": 32,
    "layers": 2,
    "dropout": 0.0,
    "lr": 3e-3,
    "epochs": 20,
    "batch_size": 128,
    "seed": 0,
    "vram_budget_gb": 12.0,
    # "cpu" by default so one config gives one result on every host; "auto" takes
    # cuda when available, "cuda" requires it
    "device": "cpu",
    # how the recurrence is evaluated: "auto" is parallel on cuda, sequential on
    # the CPU (where the seq_len^2 parallel form is the slower one); same result
    "scan": "auto",
    # CPU threads while this model computes (restored after); None: torch's default.
    # Small recurrent models are often faster on one thread than on many.
    "threads": None,
}
MODES = ("parallel", "sequential")
CHUNK_CELLS = 1 << 25  # rows per inference chunk: bounds the seq_len^2 decay tensor


def estimate_vram_gb(channels: int, seq_len: int, hidden: int, layers: int, batch_size: int) -> float:
    """fp32 weights + grads + Adam moments (4x params), plus activations (x2 for
    the backward pass), including the parallel form's seq_len^2 decay tensor."""
    params = 2 * (channels * hidden + hidden) + (layers - 1) * 2 * (hidden * hidden + hidden) + hidden + 1
    per_layer = seq_len * hidden * 5 + 2 * seq_len * seq_len * hidden
    activations = batch_size * (seq_len * channels + layers * per_layer)
    return (params * 4 * 4 + activations * 4 * 2) / 2**30


def _device(p: dict[str, Any]) -> str:
    import torch

    if p["device"] == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if p["device"] not in ("cpu", "cuda"):
        raise ValueError(f"mingru: device must be auto, cpu or cuda, got {p['device']!r}")
    return p["device"]


@contextmanager
def _threads(n: int | None):
    import torch

    before = torch.get_num_threads()
    if n:
        torch.set_num_threads(int(n))
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _scan(p: dict[str, Any], device: str) -> str:
    if p["scan"] == "auto":
        return "parallel" if device == "cuda" else "sequential"
    if p["scan"] not in MODES:
        raise ValueError(f"mingru: scan must be auto or one of {MODES}, got {p['scan']!r}")
    return p["scan"]


def build_net(channels: int, hidden: int, layers: int):
    """A ModuleDict of torch's own classes: `layers[i].z`, `layers[i].h`, `head`."""
    import torch

    blocks = []
    for i in range(layers):
        n_in = channels if i == 0 else hidden
        blocks.append(torch.nn.ModuleDict({"z": torch.nn.Linear(n_in, hidden),
                                           "h": torch.nn.Linear(n_in, hidden)}))
    return torch.nn.ModuleDict({"layers": torch.nn.ModuleList(blocks),
                                "head": torch.nn.Linear(hidden, 1)})


def mingru_layer(block, x, mode: str = "parallel"):
    """One minGRU layer over x (batch, seq_len, n_in) -> states (batch, seq_len, hidden)."""
    import torch

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    pre_z = block["z"](x)
    z = torch.sigmoid(pre_z)
    cand = block["h"](x)
    if mode == "sequential":
        h = torch.zeros_like(cand[:, 0])
        out = []
        for t in range(x.shape[1]):
            h = (1 - z[:, t]) * h + z[:, t] * cand[:, t]
            out.append(h)
        return torch.stack(out, dim=1)
    # log(1 - sigmoid(a)) = logsigmoid(-a): exact, and finite where 1 - z rounds to 0
    decay = torch.cumsum(torch.nn.functional.logsigmoid(-pre_z), dim=1)  # A_t
    diff = decay.unsqueeze(2) - decay.unsqueeze(1)  # (batch, t, s, hidden): A_t - A_s
    seq_len = x.shape[1]
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).tril()
    weights = torch.exp(diff.masked_fill(~causal[None, :, :, None], float("-inf")))
    return torch.einsum("btsh,bsh->bth", weights, z * cand)


def net_states(net, x, mode: str = "parallel", dropout: float = 0.0, training: bool = False):
    """Every layer's state sequence, [(batch, seq_len, hidden)] * layers."""
    import torch

    states = []
    for block in net["layers"]:
        x = mingru_layer(block, x, mode)
        states.append(x)
        x = torch.nn.functional.dropout(x, dropout, training)
    return states


def net_forward(net, x, mode: str = "parallel", dropout: float = 0.0, training: bool = False):
    import torch

    last = net_states(net, x, mode, dropout, training)[-1][:, -1]
    return net["head"](torch.nn.functional.dropout(last, dropout, training)).squeeze(-1)


class MinGRUBackend:
    def __init__(self) -> None:
        self._net = None
        self._params: dict[str, Any] = {}
        self._history: dict[str, list[float]] = {}

    # ------------------------------------------------------------------ input

    def _array(self, X: pl.DataFrame, where: str) -> np.ndarray:
        """Standardised (rows, seq_len, channels) float32; refuses NaN/null and a
        window grid other than the one fitted. Centred and scaled in float64, cast
        after: see `sequence.to_array`."""
        arr, channels = to_array(X)
        bad = ~np.isfinite(arr)
        if bad.any():
            raise ValueError(f"mingru {where}: {int(bad.sum())} null/NaN/inf values in the window "
                             "columns; a recurrent model cannot use missing values: fill them upstream")
        if self._net is not None and (channels != self._channels or arr.shape[1] != self._seq_len):
            raise ValueError(f"mingru {where}: windows of {arr.shape[1]} x {channels}, but the model "
                             f"was fitted on {self._seq_len} x {self._channels}")
        if self._net is None:  # fitting: these rows' statistics become the model's
            self._channels, self._seq_len = channels, arr.shape[1]
            self._mu = arr.mean(axis=(0, 1))
            sd = arr.std(axis=(0, 1))
            self._sd = np.where(sd > 0, sd, 1.0)
        return ((arr - self._mu) / self._sd).astype(np.float32)

    # ------------------------------------------------------------------ port

    def fit(
        self,
        X: pl.DataFrame,
        y: np.ndarray,
        params: dict[str, Any],
        eval_set: tuple[pl.DataFrame, np.ndarray] | None = None,
    ) -> None:
        unknown = set(params) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"mingru: unknown params {sorted(unknown)}; known: {sorted(DEFAULTS)}")
        p = {**DEFAULTS, **params}
        self._net, self._params = None, p
        import torch

        # fork_rng: seeding here must not seed whatever torch code runs next in the process
        with _threads(p["threads"]), torch.random.fork_rng():
            self._fit(X, y, p, eval_set)

    def _fit(self, X, y, p, eval_set) -> None:
        import torch

        x = self._array(X, "fit")
        y = np.asarray(y, dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("mingru fit: the target has null/NaN values")
        estimate = estimate_vram_gb(len(self._channels), self._seq_len, p["hidden"], p["layers"],
                                    p["batch_size"])
        if estimate > p["vram_budget_gb"]:
            raise MemoryError(f"config would need ~{estimate:.1f} GiB VRAM, budget is "
                              f"{p['vram_budget_gb']} GiB — shrink hidden/layers/batch_size")
        self._y_mu = float(y.mean())
        self._y_sd = float(y.std()) or 1.0
        self._history = {"train_mse": [], **({"valid_mse": []} if eval_set is not None else {})}

        torch.manual_seed(p["seed"])
        device = _device(p)
        mode = _scan(p, device)
        net = build_net(len(self._channels), p["hidden"], p["layers"]).to(device)
        optimizer = torch.optim.Adam(net.parameters(), lr=p["lr"])
        features = torch.from_numpy(x)
        target = torch.from_numpy(((y - self._y_mu) / self._y_sd).astype(np.float32))
        gen = torch.Generator().manual_seed(p["seed"])
        n = len(target)
        for _ in range(p["epochs"]):
            perm = torch.randperm(n, generator=gen)
            total = 0.0
            for start in range(0, n, p["batch_size"]):
                idx = perm[start : start + p["batch_size"]]
                optimizer.zero_grad()
                pred = net_forward(net, features[idx].to(device), mode, p["dropout"], training=True)
                loss = torch.nn.functional.mse_loss(pred, target[idx].to(device))
                loss.backward()
                optimizer.step()
                total += loss.detach().item() * len(idx)
            self._history["train_mse"].append(total / n * self._y_sd**2)  # in target units
            if eval_set is not None:
                self._net = net
                pred = self.predict(eval_set[0])
                self._history["valid_mse"].append(float(np.mean((pred - eval_set[1]) ** 2)))
                net = net.to(device)
        self._net = net.eval().cpu()  # stored on CPU: picklable, portable

    def _chunks(self, x: np.ndarray):
        rows = max(1, CHUNK_CELLS // (self._seq_len * self._seq_len * self._params["hidden"]))
        for start in range(0, len(x), rows):
            yield x[start : start + rows]

    def _run(self, X: pl.DataFrame, where: str, fn) -> np.ndarray:
        """`fn(net, batch, mode)` over X in chunks, no grad, on the configured device."""
        import torch

        if self._net is None:
            raise RuntimeError(f"mingru {where}: the model is not fitted")
        x = self._array(X, where)
        device = _device(self._params)
        net = self._net.eval().to(device)
        outs = []
        with torch.no_grad(), _threads(self._params.get("threads")):
            for chunk in self._chunks(x):
                outs.append(fn(net, torch.from_numpy(chunk).to(device), _scan(self._params, device)).cpu())
        self._net = net.cpu()
        return torch.cat(outs).numpy() if outs else np.zeros((0,), dtype=np.float32)

    def predict(self, X: pl.DataFrame) -> np.ndarray:
        out = self._run(X, "predict", net_forward)
        return out.astype(np.float64) * self._y_sd + self._y_mu

    # ------------------------------------------------------------------ capabilities

    def latent(self, X: pl.DataFrame, layer: int = -1) -> np.ndarray:
        """Final state (at the window's end) of layer `layer`: rows x hidden, float32."""
        layers = self._params.get("layers", 0)
        if not -layers <= layer < layers:
            raise ValueError(f"mingru latent: layer {layer} out of range for {layers} layer(s)")
        out = self._run(X, "latent", lambda net, b, mode: net_states(net, b, mode)[layer][:, -1])
        return out.reshape(X.height, -1).astype(np.float32, copy=False)

    def embed(self, X: pl.DataFrame) -> np.ndarray:
        return self.latent(X, -1)

    def saliency(self, X: pl.DataFrame, signed: bool = False, by_channel: bool = False) -> np.ndarray:
        """Gradient x input of the prediction, on the standardised inputs (so relative
        to each channel's mean). Default: |gradient x input| summed over channels,
        rows x seq_len (index 0 = oldest lag). `signed`: without the absolute value;
        `by_channel`: rows x seq_len x channels, not summed."""
        import torch

        if self._net is None:
            raise RuntimeError("mingru saliency: the model is not fitted")
        x = self._array(X, "saliency")
        device = _device(self._params)
        net = self._net.eval().to(device)
        with _threads(self._params.get("threads")):
            outs = [self._saliency_chunk(net, chunk, device, signed, by_channel)
                    for chunk in self._chunks(x)]
        net.zero_grad(set_to_none=True)
        self._net = net.cpu()
        shape = (0, self._seq_len, len(self._channels)) if by_channel else (0, self._seq_len)
        return torch.cat(outs).numpy() if outs else np.zeros(shape, dtype=np.float32)

    def _saliency_chunk(self, net, chunk: np.ndarray, device: str, signed: bool, by_channel: bool):
        import torch

        inp = torch.from_numpy(chunk).to(device).requires_grad_(True)
        # rows are independent, so d(sum)/dx_i = d(f_i)/dx_i
        net_forward(net, inp, _scan(self._params, device)).sum().backward()
        gi = (inp.grad * inp).detach()
        if not signed:
            gi = gi.abs()
        return (gi if by_channel else gi.sum(dim=-1)).cpu()

    def history(self) -> dict[str, list[float]]:
        return {k: list(v) for k, v in self._history.items()}

    def feature_importance(self) -> dict[str, float] | None:
        return None  # no cheap, honest gain; LatentStep's saliency_lags is the attribution
