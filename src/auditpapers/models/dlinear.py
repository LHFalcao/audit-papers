"""DLinear in NumPy.

DLinear (Zeng et al., "Are Transformers Effective for Time Series
Forecasting?", arXiv:2205.13504) splits the input window into a trend
(moving average) and a remainder, applies one linear layer to each and sums
the two outputs. The layers are shared across channels.

The model is linear in its inputs, so the gradient of the MSE loss is written
out by hand and checked against finite differences in the tests. Training
uses Adam, mini-batches, a halving learning-rate schedule and early stopping
on validation loss.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def moving_average(x: np.ndarray, kernel: int) -> np.ndarray:
    """Moving average along axis 1 with edge replication, output length == input length."""
    if kernel % 2 == 0:
        raise ValueError("kernel must be odd so the output keeps the input length")
    pad = (kernel - 1) // 2
    front = np.repeat(x[:, :1, :], pad, axis=1)
    back = np.repeat(x[:, -1:, :], pad, axis=1)
    padded = np.concatenate([front, x, back], axis=1)
    cumulative = np.cumsum(padded, axis=1)
    cumulative = np.concatenate([np.zeros_like(cumulative[:, :1, :]), cumulative], axis=1)
    return (cumulative[:, kernel:, :] - cumulative[:, :-kernel, :]) / kernel


@dataclass
class TrainHistory:
    """One dict per epoch (epoch, lr, train_loss, val_loss); the best epoch is counted from 1."""

    epochs: list[dict] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    stopped_early: bool = False

    def summary(self) -> dict:
        """What the manifest of a run keeps of its training (`training`)."""
        return {"best_epoch": self.best_epoch, "best_val_loss": self.best_val_loss,
                "epochs_run": len(self.epochs), "stopped_early": self.stopped_early}


class DLinear:
    """DLinear for inputs of shape [batch, lookback, channels].

    `predict` returns [batch, horizon, channels]. Inside, each (window, channel) pair is one
    row, so the inputs become [batch * channels, lookback]; the two weight matrices are
    [horizon, lookback] and are shared across channels.
    """

    def __init__(self, lookback: int, horizon: int, *, kernel: int = 25, seed: int = 0):
        self.lookback, self.horizon, self.kernel = lookback, horizon, kernel
        rng = np.random.default_rng(seed)
        bound = 1.0 / np.sqrt(lookback)  # the default init of a linear layer with `lookback` inputs
        self.params = {
            "w_seasonal": rng.uniform(-bound, bound, (horizon, lookback)),
            "b_seasonal": rng.uniform(-bound, bound, horizon),
            "w_trend": rng.uniform(-bound, bound, (horizon, lookback)),
            "b_trend": rng.uniform(-bound, bound, horizon),
        }

    # -- forward / backward -------------------------------------------------
    def _decompose(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        trend = moving_average(x, self.kernel)
        seasonal = x - trend
        batch, lookback, channels = x.shape
        to_rows = lambda a: a.transpose(0, 2, 1).reshape(batch * channels, lookback)
        return to_rows(seasonal), to_rows(trend)

    def _forward(self, seasonal: np.ndarray, trend: np.ndarray) -> np.ndarray:
        """The model's one equation: a linear layer on each part, summed; one output row per row."""
        return (
            seasonal @ self.params["w_seasonal"].T + self.params["b_seasonal"]
            + trend @ self.params["w_trend"].T + self.params["b_trend"]
        )

    def predict(self, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
        out = []
        for start in range(0, len(x), batch_size):
            chunk = x[start:start + batch_size]
            seasonal, trend = self._decompose(chunk)
            rows = self._forward(seasonal, trend)
            batch, _, channels = chunk.shape
            out.append(rows.reshape(batch, channels, self.horizon).transpose(0, 2, 1))
        return np.concatenate(out, axis=0)

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray) -> tuple[float, dict]:
        """Mean squared error over every element, and its gradient."""
        seasonal, trend = self._decompose(x)
        batch, _, channels = x.shape
        target = y.transpose(0, 2, 1).reshape(batch * channels, self.horizon)
        rows = self._forward(seasonal, trend)
        residual = rows - target
        loss = float(np.mean(residual ** 2))
        upstream = 2.0 * residual / residual.size
        grads = {
            "w_seasonal": upstream.T @ seasonal,
            "b_seasonal": upstream.sum(axis=0),
            "w_trend": upstream.T @ trend,
            "b_trend": upstream.sum(axis=0),
        }
        return loss, grads

    def mse(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((self.predict(x) - y) ** 2))

    # -- training -----------------------------------------------------------
    def fit(
        self,
        prepared,
        *,
        max_epochs: int,
        batch_size: int,
        learning_rate: float,
        patience: int,
        seed: int,
        lr_decay: float = 0.5,
        drop_last: bool = True,
    ) -> TrainHistory:
        """Train on ``prepared`` (a data.windows.Prepared). Restores the best weights."""
        rng = np.random.default_rng(seed + 10_000)  # shuffling stream, separate from the init stream
        train_origins = prepared.origins("train")
        val_origins = prepared.origins("val")
        if batch_size < 1 or max_epochs < 1 or patience < 1:
            raise ValueError("batch size, epochs and patience must be positive")
        if len(train_origins) < (batch_size if drop_last else 1) or len(val_origins) == 0:
            raise ValueError("not enough rows for one training batch and one validation window")
        x_val, y_val = prepared.inputs(val_origins), prepared.targets(val_origins)
        moment1 = {k: np.zeros_like(v) for k, v in self.params.items()}
        moment2 = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        history = TrainHistory()
        best_params = {k: v.copy() for k, v in self.params.items()}
        bad_epochs = 0
        for epoch in range(1, max_epochs + 1):
            lr = learning_rate * lr_decay ** (epoch - 1)
            order = rng.permutation(len(train_origins))
            usable = len(order) - (len(order) % batch_size if drop_last else 0)
            losses = []
            for start in range(0, usable, batch_size):
                origins = train_origins[order[start:start + batch_size]]
                loss, grads = self.loss_and_grads(prepared.inputs(origins), prepared.targets(origins))
                losses.append(loss)
                step += 1
                for name in self.params:
                    moment1[name] = beta1 * moment1[name] + (1 - beta1) * grads[name]
                    moment2[name] = beta2 * moment2[name] + (1 - beta2) * grads[name] ** 2
                    m_hat = moment1[name] / (1 - beta1 ** step)
                    v_hat = moment2[name] / (1 - beta2 ** step)
                    self.params[name] -= lr * m_hat / (np.sqrt(v_hat) + eps)
            val_loss = self.mse(x_val, y_val)
            if not np.isfinite(val_loss):
                raise FloatingPointError("validation loss is not finite")
            record = {"epoch": epoch, "lr": lr, "train_loss": float(np.mean(losses)), "val_loss": val_loss}
            history.epochs.append(record)
            if val_loss < history.best_val_loss:
                history.best_val_loss, history.best_epoch = val_loss, epoch
                best_params = {k: v.copy() for k, v in self.params.items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    history.stopped_early = True
                    break
        self.params = best_params
        return history
