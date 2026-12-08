"""Duffing simulation and position-history windows."""

import numpy as np
from scipy.integrate import solve_ivp


def generate_data(seed=5310, n_train=72, n_val=24, n_test=24,
                  duration=40.0, dt=0.1, delta=0.2, alpha=1.0,
                  beta=1.0, gamma=0.3, omega=1.2):
    """Split whole trajectories and normalize using training positions only."""
    if min(n_train, n_val, n_test) < 1:
        raise ValueError("Each split must contain at least one trajectory.")
    if duration <= 0 or dt <= 0:
        raise ValueError("duration and dt must be positive.")
    n_steps = round(duration / dt)
    if not np.isclose(n_steps * dt, duration):
        raise ValueError("duration must be a multiple of dt.")

    rng = np.random.default_rng(seed)
    t = np.arange(n_steps + 1) * dt
    n = n_train + n_val + n_test
    initial = rng.uniform([-1.5, -1.0], [1.5, 1.0], size=(n, 2))

    def rhs(time, state):
        x, v = state
        return [v, gamma * np.cos(omega * time)
                - delta * v - alpha * x - beta * x ** 3]

    states = []
    for state in initial:
        sol = solve_ivp(rhs, (0.0, duration), state, t_eval=t,
                        method="DOP853", rtol=1e-9, atol=1e-11)
        if not sol.success or sol.y.shape != (2, len(t)):
            raise RuntimeError(sol.message)
        states.append(sol.y)
    states = np.stack(states)

    indices = rng.permutation(n)
    train_ids = indices[:n_train]
    val_ids = indices[n_train:n_train + n_val]
    test_ids = indices[n_train + n_val:]
    x = states[:, 0, :]
    mean = x[train_ids].mean()
    std = x[train_ids].std()
    if not np.isfinite(std) or std == 0:
        raise ValueError("Training positions must have a finite, positive std.")
    z = (x - mean) / std

    return {
        "t": t,
        "states": states,
        "initial_conditions": initial,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "train": z[train_ids],
        "val": z[val_ids],
        "test": z[test_ids],
        "mean": mean,
        "std": std,
        "omega": omega,
    }


def make_windows(positions, t, omega=1.2, history=20, horizon=10, stride=2):
    """Return histories, phase at the last observed time, and future targets.

    Use horizon=10 for every training setting, then select the first K
    targets in training. This keeps the window origins identical across K.
    """
    positions = np.asarray(positions)
    t = np.asarray(t)
    if positions.ndim != 2 or t.ndim != 1 or positions.shape[1] != len(t):
        raise ValueError("Expected positions (trajectories, times) and matching t.")
    if min(history, horizon, stride) < 1:
        raise ValueError("history, horizon and stride must be positive.")
    if history + horizon > len(t):
        raise ValueError("Not enough time points for the requested windows.")

    windows = np.lib.stride_tricks.sliding_window_view(
        positions, history + horizon, axis=1
    )[:, ::stride, :]
    ends = np.arange(history - 1, len(t) - horizon, stride)
    phase = np.column_stack((np.sin(omega * t[ends]),
                             np.cos(omega * t[ends])))
    phase = np.broadcast_to(phase, (len(positions), len(ends), 2))

    histories = windows[..., :history].reshape(-1, history).copy()
    phases = phase.reshape(-1, 2).copy()
    targets = windows[..., history:].reshape(-1, horizon).copy()
    return histories, phases, targets
