"""Particle Swarm Optimisation of ANFIS premise parameters (PSO-ANFIS).

Each particle encodes all rule centres and log-widths. Its fitness is the
validation RMSE after the consequents are solved by least squares on the
training set, so PSO searches only the nonlinear part of the model.
"""

from __future__ import annotations

import numpy as np

from .anfis import ANFIS


def pso_anfis(
    model: ANFIS,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_particles: int = 20,
    iters: int = 40,
    w: float = 0.72,
    c1: float = 1.49,
    c2: float = 1.49,
    spread: float = 0.3,
    seed: int = 0,
    verbose: bool = False,
) -> ANFIS:
    rng = np.random.default_rng(seed)
    model.init_premise(X_tr)
    shape_c, shape_s = model.centers_.shape, model.log_sigmas_.shape
    base = np.concatenate([model.centers_.ravel(), model.log_sigmas_.ravel()])
    n_c = base.size // 2

    def unpack(vec):
        return vec[:n_c].reshape(shape_c), vec[n_c:].reshape(shape_s)

    def fitness(vec):
        model.centers_, model.log_sigmas_ = (a.copy() for a in unpack(vec))
        try:
            model.fit_consequents(X_tr, y_tr)
        except np.linalg.LinAlgError:
            return np.inf
        return float(np.sqrt(np.mean((model.predict(X_val) - y_val) ** 2)))

    pos = base + spread * rng.standard_normal((n_particles, base.size))
    pos[0] = base  # keep the k-means initialisation in the swarm
    vel = np.zeros_like(pos)
    pbest = pos.copy()
    pbest_f = np.array([fitness(p) for p in pos])
    g = int(np.argmin(pbest_f))
    gbest, gbest_f = pbest[g].copy(), pbest_f[g]

    for it in range(iters):
        r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        pos = pos + vel
        f = np.array([fitness(p) for p in pos])
        improved = f < pbest_f
        pbest[improved], pbest_f[improved] = pos[improved], f[improved]
        g = int(np.argmin(pbest_f))
        if pbest_f[g] < gbest_f:
            gbest, gbest_f = pbest[g].copy(), pbest_f[g]
        if verbose:
            print(f"PSO iter {it + 1:3d}  best val RMSE={gbest_f:.5f}")

    fitness(gbest)  # load best parameters into the model
    return model
