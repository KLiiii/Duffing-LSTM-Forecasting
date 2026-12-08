"""Single-step and recursive multi-step training."""

from pathlib import Path
from time import perf_counter

import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import serialization


def rollout(model, variables, histories, phases, steps, omega=1.2, dt=0.1):
    """Feed predictions back while advancing the known forcing phase."""
    angle = omega * dt

    def next_step(carry, _):
        window, phase = carry
        prediction = model.apply(variables, window, phase)
        window = jnp.concatenate((window[:, 1:], prediction[:, None]), axis=1)
        sin_phase, cos_phase = phase[:, 0], phase[:, 1]
        phase = jnp.stack((sin_phase * jnp.cos(angle) + cos_phase * jnp.sin(angle),
                           cos_phase * jnp.cos(angle) - sin_phase * jnp.sin(angle)),
                          axis=-1)
        return (window, phase), prediction

    _, predictions = jax.lax.scan(next_step, (histories, phases), None, length=steps)
    return predictions.T


def train_model(model, training_windows, validation_positions, t, horizon=1,
                seed=0, updates=10000, batch_size=128, learning_rate=0.001,
                validate_every=500, validation_horizon=100, omega=1.2,
                checkpoint_path=None, verbose=True):
    """Train on standardized positions; select by validation rollout NRMSE.

    training_windows is the (histories, phases, targets) tuple from data.py.
    All K settings should receive the same tuple with ten future targets.
    """
    histories, phases, targets = [jnp.asarray(a, dtype=jnp.float32)
                                  for a in training_windows]
    validation = jnp.asarray(validation_positions, dtype=jnp.float32)
    history = histories.shape[1]
    t = np.asarray(t)
    if horizon < 1 or horizon > targets.shape[1]:
        raise ValueError("horizon must fit within the supplied future targets.")
    if min(updates, batch_size, validate_every, validation_horizon) < 1:
        raise ValueError("Training counts and validation horizon must be positive.")
    if len(histories) == 0 or phases.shape != (len(histories), 2):
        raise ValueError("Expected nonempty histories and two phase features.")
    if targets.shape[0] != len(histories):
        raise ValueError("Histories and targets must have matching rows.")
    if validation.ndim != 2 or validation.shape[1] != len(t):
        raise ValueError("Validation positions must match the time grid.")
    if history + validation_horizon > len(t):
        raise ValueError("Validation trajectories are too short.")
    dt = float(t[1] - t[0])
    if dt <= 0 or not np.allclose(np.diff(t), dt):
        raise ValueError("The time grid must be uniformly increasing.")

    variables = model.init(jax.random.PRNGKey(seed), histories[:1], phases[:1])
    optimizer = optax.chain(optax.clip_by_global_norm(1.0),
                            optax.adam(learning_rate))
    opt_state = optimizer.init(variables)
    rng = np.random.default_rng(seed)

    def loss_fn(params, x, p, y):
        predictions = rollout(model, params, x, p, horizon, omega, dt)
        return jnp.mean((predictions - y[:, :horizon]) ** 2)

    @jax.jit
    def update(params, state, x, p, y):
        loss, grads = jax.value_and_grad(loss_fn)(params, x, p, y)
        changes, state = optimizer.update(grads, state, params)
        params = optax.apply_updates(params, changes)
        leaves = jax.tree_util.tree_leaves((params, state, grads))
        finite = jnp.isfinite(loss) & jnp.all(jnp.stack(
            [jnp.all(jnp.isfinite(a)) for a in leaves]))
        return params, state, loss, finite

    val_window = validation[:, :history]
    phase = jnp.array([np.sin(omega * t[history - 1]),
                       np.cos(omega * t[history - 1])], dtype=jnp.float32)
    val_phase = jnp.broadcast_to(phase, (len(validation), 2))
    val_truth = validation[:, history:history + validation_horizon]

    @jax.jit
    def validate(params):
        predictions = rollout(model, params, val_window, val_phase,
                              validation_horizon, omega, dt)
        return jnp.sqrt(jnp.mean((predictions - val_truth) ** 2))

    # Compile before timing the optimization loop.
    dummy = np.zeros(batch_size, dtype=int)
    start = perf_counter()
    update_fn = update.lower(variables, opt_state, histories[dummy],
                             phases[dummy], targets[dummy]).compile()
    validate_fn = validate.lower(variables).compile()
    compilation_seconds = perf_counter() - start

    best_variables = None
    best_score = float("inf")
    best_step = None
    records = []
    status = "completed"
    failure_step = None
    start = perf_counter()
    for step in range(1, updates + 1):
        indices = rng.integers(len(histories), size=batch_size)
        variables, opt_state, loss, finite = update_fn(
            variables, opt_state, histories[indices], phases[indices], targets[indices])
        if not bool(finite):
            status, failure_step = "nonfinite_training", step
            break
        if step % validate_every == 0 or step == updates:
            score = float(validate_fn(variables))
            records.append({"step": step, "batch_loss": float(loss),
                            "validation_nrmse": score})
            if not np.isfinite(score):
                status, failure_step = "nonfinite_validation", step
                break
            if score < best_score:
                best_score = score
                best_variables = jax.tree_util.tree_map(lambda a: a.copy(), variables)
                best_step = step
            if verbose:
                print(f"Step {step}: loss={float(loss):.6f}, val NRMSE={score:.6f}")
    # Host reads above synchronize device computations before this timer stops.
    training_seconds = perf_counter() - start

    if checkpoint_path is not None and best_variables is not None:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(serialization.to_bytes(best_variables))

    return {"variables": best_variables, "history": records,
            "best_step": best_step, "best_validation_nrmse": best_score,
            "status": status, "failure_step": failure_step,
            "compilation_seconds": compilation_seconds,
            "training_seconds": training_seconds, "seed": seed,
            "horizon": horizon, "updates_completed": step}
