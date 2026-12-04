"""Forced exploration and cumulative tracking (Section 4, Sampling rule; Appendix C.3)."""
import math

import numpy as np


def project_lower_simplex(target, epsilon):
    """Euclidean projection of `target` onto {v in simplex : v_a >= epsilon}."""
    target = np.asarray(target, dtype=float)
    K = len(target)
    mass = 1.0 - K * epsilon
    if epsilon < 0 or mass < 0:
        raise ValueError("empty lower simplex")
    if mass == 0:
        return np.full(K, epsilon)
    z = target - epsilon
    u = np.sort(z)[::-1]
    cssv = np.cumsum(u) - mass
    active = np.flatnonzero(u - cssv / np.arange(1, K + 1) > 0)
    threshold = cssv[active[-1]] / (active[-1] + 1)
    return np.maximum(z - threshold, 0) + epsilon


class CTracking:
    """A_b = argmax_a (sum_{t<=b} w~_{t,a} - N_a(b-1)), with w~_b the target projected onto
    entries >= eps_b = 1 / (2 sqrt(K^2 + b))."""

    def __init__(self, num_actions):
        self.N = np.zeros(num_actions, dtype=np.int64)
        self.W_tar = np.zeros(num_actions)
        self.pending = None

    def submit(self, target, projection=True):
        if self.pending is not None:
            raise RuntimeError("one target per block")
        K, b = len(self.N), int(self.N.sum()) + 1
        target = np.asarray(target, float)
        if target.shape != self.N.shape or np.any(target < -1e-12) or not np.isclose(target.sum(), 1):
            raise ValueError("the target must be a probability vector")
        epsilon = 1 / (2 * math.sqrt(K * K + b)) if projection else 0.0
        projected = project_lower_simplex(target, epsilon)
        self.W_tar += projected
        self.pending = int(np.argmax(self.W_tar - self.N))
        return self.pending, projected

    def observe(self, action):
        if action != self.pending:
            raise RuntimeError("the observed block does not match the chosen controller")
        self.N[action] += 1
        self.pending = None
