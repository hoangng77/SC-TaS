"""Floating sufficient statistics of the observed transitions (used to propose fits, not to bound)."""
from __future__ import annotations

import copy
import math

import numpy as np


class SufficientStats:
    """S(theta) = sum_t (y_t - Phi_t theta)(y_t - Phi_t theta)^T with y_t = x_{t+1} - base_t.

    Stored as R0 = sum y y^T, R1[i] = sum y Phi[:, i]^T, R2[i, j] = sum Phi[:, i] Phi[:, j]^T.
    """

    def __init__(self, model):
        self.model = model
        d, p = model.state_dim, model.param_dim
        self.R0 = np.zeros((d, d))
        self.R1 = np.zeros((p, d, d))
        self.R2 = np.zeros((p, p, d, d))
        self._blocks = []
        self.n = 0

    @property
    def snapshot_id(self):
        """Identifies the observed prefix: (blocks, transitions)."""
        return (len(self._blocks), self.n)

    @property
    def blocks(self):
        return tuple(self._blocks)

    def add_block(self, block):
        d, m, H = self.model.state_dim, self.model.input_dim, self.model.H
        if np.shape(block.x) != (H, d) or np.shape(block.x_next) != (H, d) or np.shape(block.u) != (H, m):
            raise ValueError('block dimensions do not match the model')
        if not all(np.isfinite(a).all() for a in (block.x, block.u, block.x_next)):
            raise ValueError('nonfinite observation')
        block = copy.copy(block)
        for name in ('x', 'u', 'x_next'):
            array = np.ascontiguousarray(getattr(block, name), dtype=float).copy()
            array.setflags(write=False)
            object.__setattr__(block, name, array)
        r0, r1, r2 = np.zeros_like(self.R0), np.zeros_like(self.R1), np.zeros_like(self.R2)
        for x, u, nxt in zip(block.x, block.u, block.x_next):
            base, phi = self.model.base_and_features(x, u, block.action)
            y = nxt - base
            r0 += np.outer(y, y)
            r1 += np.einsum("d,ei->ide", y, phi)
            r2 += np.einsum("di,ej->ijde", phi, phi)
        self.R0 += r0
        self.R1 += r1
        self.R2 += r2
        self.n += H
        self._blocks.append(block)

    def scatter(self, theta):
        theta = np.asarray(theta, dtype=float)
        out = (self.R0 - np.einsum("i,ide->de", theta, self.R1 + self.R1.swapaxes(-1, -2))
               + np.einsum("i,ijde,j->de", theta, self.R2, theta))
        return (out + out.T) / 2

    def derivative(self, theta):
        theta = np.asarray(theta, dtype=float)
        return (-(self.R1 + self.R1.swapaxes(-1, -2))
                + np.einsum("j,ijde->ide", theta, self.R2 + self.R2.swapaxes(0, 1)))

    def profile(self, theta, gradient=False):
        """Profile negative log-likelihood J(theta, S(theta)/n) in nats; +inf if S is singular."""
        failed = (math.inf, np.zeros(self.model.param_dim)) if gradient else math.inf
        if self.n < self.model.state_dim:
            return failed
        S = self.scatter(theta)
        if not np.isfinite(S).all():
            return failed
        try:
            chol = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return failed
        d, n = self.model.state_dim, self.n
        logdet = 2 * np.log(np.diag(chol)).sum() - d * math.log(n)
        value = n * d / 2 * (math.log(2 * math.pi) + 1) + n / 2 * logdet
        if not gradient:
            return float(value)
        grad = n / 2 * np.einsum("ij,kji->k", np.linalg.inv(S), self.derivative(theta))
        return float(value), grad

    def covariance(self, theta):
        """Q_hat(theta) = S(theta) / n, eq. (8)."""
        return self.scatter(theta) / self.n
