"""Affine models x' = base(x, u, a) + Phi(x, u, a) theta + noise, and the static benchmark S1.

A model exposes floating features for fitting and planning, and exact features
(Fractions or Arb balls) for the certificates. Hypotheses are boxes in theta.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
from typing import Any

import numpy as np


def _fractions(values):
    a = np.asarray(values)
    return np.array([v if isinstance(v, Fraction) else Fraction.from_float(float(v))
                     for v in a.flat], dtype=object).reshape(a.shape)


def _decimal_fractions(values):
    a = np.asarray(values)
    return np.array([v if isinstance(v, Fraction) else Fraction(str(v))
                     for v in a.flat], dtype=object).reshape(a.shape)


def default_prior():
    """Pi_h: uniform theta on the box, inverse-Wishart(d + 2, I) for Q."""
    return {'theta': 'uniform_within_each_mode', 'Q_family': 'finite_inverse_wishart_mixture',
            'nu_rule': 'd+2', 'component_scales': [1.0], 'weights': [1.0],
            'fixed_before_data': True, 'truth_conditioned': False}


@dataclass
class Model:
    """Linear-in-state affine model; with `static_features` set, Phi does not depend on (x, u)."""
    name: str
    A_base: np.ndarray
    B_fixed: np.ndarray
    A_terms: np.ndarray
    B_terms: np.ndarray
    boxes: np.ndarray
    controls: list[tuple[np.ndarray, np.ndarray]]
    names: list[str]
    H: int
    x0: np.ndarray
    prior: dict[str, Any]
    static_features: np.ndarray | None = None
    exact_definition: dict[str, Any] | None = None
    public_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for key in ('A_base', 'B_fixed', 'A_terms', 'B_terms', 'boxes', 'x0'):
            setattr(self, key, np.asarray(getattr(self, key), dtype=float))
        self.controls = [(np.asarray(k, float), np.asarray(r, float)) for k, r in self.controls]
        if self.static_features is not None:
            self.static_features = np.asarray(self.static_features, float)
        d, m, p = self.state_dim, self.input_dim, self.param_dim
        if self.A_base.shape != (d, d) or self.A_terms.shape != (p, d, d):
            raise ValueError('state matrix dimensions')
        if self.B_fixed.shape != (d, m) or self.B_terms.shape != (p, d, m):
            raise ValueError('input matrix dimensions')
        if (self.boxes.shape != (self.num_modes, p, 2) or not np.isfinite(self.boxes).all()
                or np.any(self.boxes[..., 0] > self.boxes[..., 1])):
            raise ValueError('hypotheses must be nonempty boxes')
        if self.static_features is not None and self.static_features.shape != (self.num_actions, d, p):
            raise ValueError('static features must have shape (K, d, p)')
        if self.exact_definition is None:
            self.exact_definition = {key: _fractions(getattr(self, key)) for key in
                                     ('A_base', 'B_fixed', 'A_terms', 'B_terms')}
            self.exact_definition['boxes'] = _decimal_fractions(self.boxes)
            self.exact_definition['static_features'] = (None if self.static_features is None
                                                        else _fractions(self.static_features))
            self.exact_definition['controls'] = [(_fractions(k), _fractions(r)) for k, r in self.controls]
            self.exact_definition['x0'] = _fractions(self.x0)
        self.exact_definition['parameter_boxes'] = self.exact_definition['boxes']

    @property
    def state_dim(self): return self.A_base.shape[0]

    @property
    def input_dim(self): return self.B_fixed.shape[1]

    @property
    def param_dim(self): return self.A_terms.shape[0]

    @property
    def num_actions(self): return len(self.controls)

    @property
    def num_modes(self): return len(self.boxes)

    @property
    def initialization_blocks(self):
        """B_init = K + d + 2 uniform blocks before the planner is used."""
        return self.num_actions + self.state_dim + 2

    def control(self, action, t, x):
        k, r = self.controls[int(action)]
        return -k @ np.asarray(x) + r[int(t)]

    def base_and_features(self, x, u, action):
        x, u = np.asarray(x, float), np.asarray(u, float)
        base = self.A_base @ x + self.B_fixed @ u
        if self.static_features is not None:
            return base, self.static_features[int(action)].copy()
        phi = np.einsum('pij,j->ip', self.A_terms, x) + np.einsum('pij,j->ip', self.B_terms, u)
        return base, phi

    def exact_base_and_features(self, x, u, action):
        e = self.exact_definition
        x, u = _fractions(x), _fractions(u)
        base = e['A_base'] @ x + e['B_fixed'] @ u
        if e['static_features'] is not None:
            return base, e['static_features'][int(action)].copy()
        phi = np.stack([e['A_terms'][j] @ x + e['B_terms'][j] @ u
                        for j in range(self.param_dim)], axis=1)
        return base, phi

    def mean(self, theta, x, u, action):
        base, phi = self.base_and_features(x, u, action)
        return base + phi @ np.asarray(theta, float)


def _static(name, phi, boxes):
    phi = np.asarray(phi, float)
    k, d, p = phi.shape
    return Model(name, np.zeros((d, d)), np.zeros((d, d)), np.zeros((p, d, d)),
                 np.zeros((p, d, d)), boxes,
                 [(np.zeros((d, d)), np.zeros((1, d))) for _ in range(k)],
                 [f'action_{a + 1}' for a in range(k)], 1, np.zeros(d), default_prior(), phi)


def make_s1(alpha_deg=90., strengths=(4., 3.)):
    """S1: y = phi_a theta + eps, phi_1 = (2, 0), phi_2 = sqrt(3) (cos alpha, sin alpha), Q* = I.

    Hypotheses theta in [-0.2, 0.2] (nominal) and [1, 1.4] (fault).
    """
    alpha = math.radians(alpha_deg)
    m1, m2 = strengths
    phi = np.array([[math.sqrt(m1), 0.],
                    [math.sqrt(m2) * math.cos(alpha), math.sqrt(m2) * math.sin(alpha)]])[:, :, None]
    return _static('S1', phi, [[[-.2, .2]], [[1., 1.4]]])


def make_model(name='S1', **options):
    if name == 'S1':
        return make_s1(options.get('alpha_deg', 90.), options.get('strengths', (4., 3.)))
    from .plants import make_plant
    return make_plant(name)
