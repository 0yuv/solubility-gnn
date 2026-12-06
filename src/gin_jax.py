"""JAX implementation of the GIN, for a cross-framework comparison.

This is the same architecture as `gin.py` (PyTorch), re-implemented in JAX with
explicit message passing, trained on the same scaffold split. The point is a real,
honest cross-framework benchmark: do the two frameworks reach the same accuracy on
this task, and how do their speeds compare on CPU?

An implementation difference that would make the comparison unfair is fixed on
purpose: both use the same atom features, the same layer count, the same hidden width,
the same learning rate, the same batch size, the same seeded split, and the same
number of training steps. Only the framework differs.

Because JAX on CPU does not beat a tuned PyTorch for a graph this small, the honest
result may be "PyTorch is faster here". That is reported, not hidden.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load, scaffold_split  # noqa: E402
from gin import (  # noqa: E402
    BATCH,
    EPOCHS,
    HIDDEN,
    LAYERS,
    LR,
    SEEDS,
    build_dataset,
    collate,
)

# Same collate returns torch tensors; convert to numpy once, reuse every step.
def np_batch(graphs, idx):
    X, A, M = collate([graphs[k] for k in idx])
    return X.numpy(), A.numpy(), M.numpy()


def init_params(rng, in_dim, hidden, layers):
    # Match PyTorch nn.Linear default: U(-1/sqrt(fan_in), 1/sqrt(fan_in)), zero bias.
    def dense(key, nin, nout):
        limit = 1.0 / jnp.sqrt(nin)
        w = jax.random.uniform(key, (nin, nout), minval=-limit, maxval=limit)
        b = jnp.zeros((nout,))
        return w, b

    params = {"inp": dense(rng, in_dim, hidden)}
    p_layers = []
    for _ in range(layers):
        rng, k = jax.random.split(rng)
        # eps as a scalar; two-layer MLP like the PyTorch version.
        eps = jnp.zeros((1,))
        l1 = dense(k, hidden, hidden * 2)
        rng, k = jax.random.split(rng)
        l2 = dense(k, hidden * 2, hidden)
        p_layers.append({"eps": eps, "l1": l1, "l2": l2})
    params["layers"] = p_layers
    rng, k = jax.random.split(rng)
    params["head1"] = dense(k, hidden, hidden)
    rng, k = jax.random.split(rng)
    params["head2"] = dense(k, hidden, 1)
    return params


def apply_linear(p, x):
    w, b = p
    return x @ w + b


def gin_forward(params, X, A, M):
    h = jax.nn.relu(apply_linear(params["inp"], X)) * M[..., None]
    for lp in params["layers"]:
        neigh = jnp.einsum("bij,bjd->bid", A, h)
        h = (1.0 + lp["eps"]) * h + neigh
        h = jax.nn.relu(apply_linear(lp["l1"], h))
        h = apply_linear(lp["l2"], h)
        h = h * M[..., None]
    h = (h * M[..., None]).sum(axis=1)
    h = jax.nn.relu(apply_linear(params["head1"], h))
    return apply_linear(params["head2"], h).squeeze(-1)


def loss_fn(params, X, A, M, y):
    pred = gin_forward(params, X, A, M)
    return jnp.mean((pred - y) ** 2)


def train_one(seed, graphs, keep, y_all, tr, te):
    idx_map = {orig: k for k, orig in enumerate(keep)}
    tr_g = [idx_map[i] for i in tr if i in idx_map]
    te_g = [idx_map[i] for i in te if i in idx_map]

    rng = jax.random.PRNGKey(seed)
    rng, init_key = jax.random.split(rng)
    params = init_params(init_key, X_dim(), HIDDEN, LAYERS)
    opt = optax.adam(LR)
    opt_state = opt.init(params)

    @jax.jit
    def step(params, opt_state, X, A, M, y):
        loss, grads = jax.value_and_grad(loss_fn)(params, X, A, M, y)
        updates, opt_state = opt.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    @jax.jit
    def predict(params, X, A, M):
        return gin_forward(params, X, A, M)

    rng_np = np.random.RandomState(seed)
    t0 = time.time()
    for epoch in range(EPOCHS):
        rng_np.shuffle(tr_g)
        for start in range(0, len(tr_g), BATCH):
            b = tr_g[start:start + BATCH]
            if not b:
                continue
            X, A, M = np_batch(graphs, b)
            y = jnp.asarray([y_all[keep[k]] for k in b], dtype=jnp.float32)
            params, opt_state, _ = step(params, opt_state,
                                        jnp.asarray(X), jnp.asarray(A),
                                        jnp.asarray(M), y)
    train_s = time.time() - t0

    X, A, M = np_batch(graphs, te_g)
    yt = np.array([y_all[keep[k]] for k in te_g])
    pred = np.asarray(predict(params, jnp.asarray(X), jnp.asarray(A), jnp.asarray(M)))
    rmse = float(np.sqrt(np.mean((pred - yt) ** 2)))
    mae = float(np.mean(np.abs(pred - yt)))
    return {"rmse": rmse, "mae": mae, "train_seconds": train_s}


_X_DIM = None


def X_dim():
    global _X_DIM
    if _X_DIM is None:
        from gin import FEAT_DIM
        _X_DIM = FEAT_DIM
    return _X_DIM


def main():
    df = load()
    graphs, keep = build_dataset(df)
    y_all = df["y"].values

    results = {}
    for seed in SEEDS:
        tr, va, te = scaffold_split(df, seed=seed)
        r = train_one(seed, graphs, keep, y_all, tr, te)
        results[seed] = r
        print(f"seed {seed}: JAX test RMSE {r['rmse']:.3f} "
              f"MAE {r['mae']:.3f} train {r['train_seconds']:.1f}s", flush=True)

    rmses = [results[s]["rmse"] for s in SEEDS]
    times = [results[s]["train_seconds"] for s in SEEDS]
    out = {
        "framework": "jax",
        "device": str(jax.devices()[0]),
        "seeds": results,
        "mean_rmse": float(np.mean(rmses)),
        "std_rmse": float(np.std(rmses)),
        "mean_train_seconds": float(np.mean(times)),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/gin_jax.json").write_text(json.dumps(out, indent=2))
    print(f"\nJAX test RMSE: {np.mean(rmses):.3f} +/- {np.std(rmses):.3f}")
    print(f"mean train time: {np.mean(times):.1f}s")
    print("wrote results/gin_jax.json")


if __name__ == "__main__":
    main()
