"""The allocation rules compared in the paper. All of them use the same fit, certificate and tracking.

    P1 / sctas    SC-TaS: adaptive, log-determinant rate (5)
    P2 / knownq   Known-Q: adaptive, trace rate D_known with the plug-in covariance
    P3 / uniform  equal shares
    DOPT / dopt   classical D-optimal design: fixed w maximising log det of the Fisher information,
                  computed once at the nominal box centre with the true noise covariance
    F1_FE, F2_FE  oracle targets w* and w^tr computed at the true (theta*, Q*)   (Appendix E)
"""
import numpy as np
from scipy.optimize import minimize

from .runner import run_trial

ALIASES = {"sctas": "P1", "knownq": "P2", "uniform": "P3", "dopt": "DOPT"}
_DOPT_CACHE = {}


def fisher_tensors(model, n=120, seed=3, sigma=1.0):
    """F_a = E[(1/H) sum_s Phi_s^T Phi_s] at the nominal box centre (Q = I in scaled units)."""
    if getattr(model, "static_features", None) is not None:
        phi = np.asarray(model.static_features, float)
        return np.einsum("adp,adq->apq", phi, phi)
    theta0 = np.asarray(model.boxes[0], float).mean(axis=1)
    rng = np.random.default_rng(seed)
    p, K = model.param_dim, model.num_actions
    F = np.zeros((K, p, p))
    for a in range(K):
        for _ in range(n):
            x = model.x0.copy()
            for t in range(model.H):
                u = model.control(a, t, x)
                _, phi = model.base_and_features(x, u, a)
                F[a] += phi.T @ phi / model.H
                x = model.mean(theta0, x, u, a) + sigma * rng.standard_normal(model.state_dim)
        F[a] /= n
    return F


def d_optimal_allocation(model):
    """argmax_w log det(sum_a w_a F_a) over the simplex (Nelder-Mead from several starts)."""
    sf = getattr(model, "static_features", None)
    key = (model.name, None if sf is None else np.asarray(sf, float).tobytes(),
           np.asarray(model.boxes, float).tobytes())
    if key in _DOPT_CACHE:
        return _DOPT_CACHE[key]
    F = fisher_tensors(model)
    K = F.shape[0]

    def neg(z):
        w = np.abs(z) / np.abs(z).sum()
        s, ld = np.linalg.slogdet(np.einsum("a,akl->kl", w, F))
        return -ld if s > 0 else 1e9

    best = (np.inf, None)
    for s0 in [np.ones(K) / K] + [np.eye(K)[i] * .9 + .1 / K for i in range(K)]:
        r = minimize(neg, s0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-10, fatol=1e-12))
        if r.fun < best[0]:
            best = (r.fun, np.abs(r.x) / np.abs(r.x).sum())
    w = best[1]
    w[w < 1e-6] = 0.0
    w = w / w.sum()
    _DOPT_CACHE[key] = w
    return w


def oracle_allocation(model, truth, objective="logdet", max_cells=512):
    """w* (logdet) or w^tr (trace) at the true instance; available only in simulation."""
    from .planner import plan_allocation
    return plan_allocation(model, truth.theta, truth.Q, truth.label, objective=objective,
                           max_cells=max_cells, tolerance=1e-5).w


def run(model, truth, rule, *, output, replication, seed, B_max, log_inv_delta=320.0,
        continuation=False, max_cells=512, skip_thresholds=None):
    """Run one trial of `rule` (see the module docstring)."""
    rule = ALIASES.get(rule, rule)
    common = dict(replication=replication, seed=seed, output=output, B_max=B_max, max_cells=max_cells,
                  oracle_max_cells=max_cells, log_inv_delta=log_inv_delta, continuation=continuation,
                  skip_thresholds=skip_thresholds, precision_bits=128)
    if rule in ("P1", "P2", "P3"):
        return run_trial(model, truth, method=rule, **common)
    if rule == "DOPT":
        return run_trial(model, truth, method="fixed", fixed_allocation=d_optimal_allocation(model), **common)
    if rule in ("F1_FE", "F2_FE"):
        w = oracle_allocation(model, truth, "logdet" if rule == "F1_FE" else "trace", max_cells)
        return run_trial(model, truth, method="fixed", fixed_allocation=w, **common)
    raise ValueError(f"unknown rule {rule}")
