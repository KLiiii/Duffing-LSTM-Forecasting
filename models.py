"""Baselines and neural predictors for the next standardized position."""

import numpy as np
import jax.numpy as jnp
from flax import linen as nn


def persistence(histories, phases=None):
    return histories[:, -1]


def fit_ridge(histories, phases, targets, alpha=0.01):
    """Minimize mean squared error + alpha * squared weights."""
    if alpha < 0:
        raise ValueError("alpha must be nonnegative.")
    X = np.column_stack((histories, phases, np.ones(len(histories))))
    y = np.asarray(targets)
    if y.ndim == 2:
        y = y[:, 0]
    penalty = np.eye(X.shape[1])
    penalty[-1, -1] = 0.0
    return np.linalg.solve(X.T @ X / len(X) + alpha * penalty,
                           X.T @ y / len(X))


def predict_ridge(weights, histories, phases):
    X = np.column_stack((histories, phases, np.ones(len(histories))))
    return X @ weights


class MLP(nn.Module):
    hidden_sizes: tuple = (32, 32)

    @nn.compact
    def __call__(self, histories, phases):
        x = jnp.concatenate((histories, phases), axis=-1)
        for width in self.hidden_sizes:
            x = nn.tanh(nn.Dense(width)(x))
        return nn.Dense(1)(x)[..., 0]


class LSTM(nn.Module):
    hidden_size: int = 32

    @nn.compact
    def __call__(self, histories, phases):
        # Each window starts with zero hidden and cell states.
        h = jnp.zeros((histories.shape[0], self.hidden_size), dtype=histories.dtype)
        c = jnp.zeros_like(h)
        gates = nn.Dense(4 * self.hidden_size, name="gates")

        for step in range(histories.shape[1]):
            x = histories[:, step:step + 1]
            values = gates(jnp.concatenate((x, h), axis=-1))
            i, f, g, o = jnp.split(values, 4, axis=-1)
            i = nn.sigmoid(i)
            f = nn.sigmoid(f + 1.0)
            g = nn.tanh(g)
            o = nn.sigmoid(o)
            c = f * c + i * g
            h = o * nn.tanh(c)

        x = jnp.concatenate((h, phases), axis=-1)
        return nn.Dense(1, name="output")(x)[..., 0]
