"""Joint estimation of (theta, Q) on every hypothesis box with a certified admission check.

For each box, L-BFGS-B on the profile J(theta, Q_hat(theta)) proposes a candidate; the certificate
module then bounds the box minimum from below and the candidate's value from above (Section 4,
Joint estimation). The fit is admitted when every bound is valid and the gap is at most kappa.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from fractions import Fraction
import copy
import itertools
import math
import time
import warnings

import numpy as np
from scipy.optimize import minimize

from .io import jsonable


@dataclass
class FitResult:
    label: int | None
    theta: np.ndarray | None
    Q: np.ndarray | None
    feasible_objective_upper: float
    global_objective_lower: float
    global_gap_upper: float
    per_mode: list
    status: str
    snapshot_id: tuple
    candidate_valid: bool = False

    def __post_init__(self):
        self.theta = None if self.theta is None else np.asarray(self.theta).copy()
        self.Q = None if self.Q is None else np.asarray(self.Q, float).copy()
        self.per_mode = copy.deepcopy(self.per_mode)
        self.snapshot_id = tuple(self.snapshot_id)

    @property
    def available(self):
        """Admitted: certified global gap <= kappa and a valid covariance estimate."""
        return self.status == 'global_gap_verified' and self.candidate_valid

    def to_dict(self):
        value = asdict(self)
        value['available'] = self.available
        value['theta_display'] = None if self.theta is None else np.asarray(self.theta, float)
        return jsonable(value)


def _box_coordinates(exact_box, p):
    """Exact box, indices of its free coordinates, and float bounds that stay inside the box."""
    exact = tuple((Fraction(lo), Fraction(hi)) for lo, hi in exact_box)
    if len(exact) != p or any(lo > hi for lo, hi in exact):
        raise ValueError('parameter box dimension or orientation')
    free = [j for j, (lo, hi) in enumerate(exact) if lo != hi]
    bounds = []
    for j in free:
        lo, hi = exact[j]
        left, right = float(lo), float(hi)
        if Fraction(left) < lo:
            left = math.nextafter(left, math.inf)
        if Fraction(right) > hi:
            right = math.nextafter(right, -math.inf)
        if left > right:
            return exact, free, None
        bounds.append((left, right))
    return exact, free, np.asarray(bounds, float).reshape(-1, 2)


def _restore_point(free_point, exact, free):
    fixed = len(free) != len(exact)
    point = np.asarray([lo for lo, _ in exact], dtype=object if fixed else float)
    for j, value in zip(free, free_point):
        point[j] = float(value)
    return point


def _feasible_point(candidate, exact_box, p):
    exact, free, bounds = _box_coordinates(exact_box, p)
    if bounds is None:
        return None
    candidate = np.asarray(candidate, dtype=object)
    if not np.isfinite(np.asarray(candidate, float)).all():
        return None
    reduced = np.clip(np.asarray(candidate, float)[free], bounds[:, 0], bounds[:, 1])
    return _restore_point(reduced, exact, free)


_NUMERICAL_EXCEPTIONS = (np.linalg.LinAlgError, FloatingPointError, OverflowError)


def propose_modes(stats, previous=None, *, deadline=None):
    """Local profile minimisation on each box from its centre, its corners and the previous fit."""
    output = []
    for h, exact_box in enumerate(stats.model.exact_definition['boxes']):
        exact, free, box = _box_coordinates(exact_box, stats.model.param_dim)
        mode = {'label': h, 'theta': None, 'J_reference': math.inf,
                'J_feasible_upper': math.inf, 'J_global_lower': -math.inf,
                'gap': math.inf, 'status': 'uncertified_reference', 'rigorous': False}
        output.append(mode)
        if box is None:
            continue
        starts = [box.mean(axis=1)] if free else [np.empty(0)]
        if free:
            starts.extend(np.asarray(v) for v in itertools.product(*box.tolist()))
            if previous is not None and h < len(previous.per_mode):
                point = previous.per_mode[h].get('theta')
                if point is not None:
                    point = np.asarray(point, float)
                    if np.isfinite(point).all():
                        starts.insert(0, np.clip(point[free], box[:, 0], box[:, 1]))
        for start in starts:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            try:
                point = _restore_point(start, exact, free)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    value = stats.profile(point)
                    if math.isfinite(value) and value < mode['J_reference']:
                        mode['J_reference'], mode['theta'] = value, point.copy()
                    if not math.isfinite(value) or not free:
                        continue

                    def objective(z):
                        value, grad = stats.profile(_restore_point(z, exact, free), gradient=True)
                        return value, np.asarray(grad, float)[free]

                    fit = minimize(objective, start, jac=True, bounds=box.tolist(), method='L-BFGS-B',
                                   options={'ftol': 1e-13, 'gtol': 1e-8, 'maxiter': 150})
                    reduced = np.clip(np.asarray(fit.x, float), box[:, 0], box[:, 1])
                    point = _restore_point(reduced, exact, free)
                    value = stats.profile(point)
                    if (np.isfinite(np.asarray(point, float)).all() and math.isfinite(value)
                            and value < mode['J_reference']):
                        mode['J_reference'], mode['theta'] = value, point.copy()
            except _NUMERICAL_EXCEPTIONS:
                continue
        if mode['theta'] is not None:
            mode['Q_candidate'] = stats.covariance(mode['theta'])
    return output


def unavailable_fit(stats, status='insufficient_data'):
    return FitResult(None, None, None, math.inf, -math.inf, math.inf, [], status, stats.snapshot_id)


def _current_scatter(stats, scatter, precision_bits):
    """Arb statistics of the current prefix, extending `scatter` when it holds an earlier prefix."""
    from .certificates import ArbScatter
    blocks = stats.blocks
    if scatter is None or scatter.precision_bits != precision_bits or scatter.blocks > len(blocks):
        return ArbScatter.from_blocks(stats.model, blocks, precision_bits=precision_bits)
    for block in blocks[scatter.blocks:]:
        scatter.add_block(stats.model, block)
    return scatter


def fit_all_modes(stats, *, max_cells=256, gap_target=.05, previous=None, scatter=None,
                  deadline=None, precision_bits=128):
    """Fit every box, certify each box minimum, and pick the fitted hypothesis (smallest upper bound).

    Returns (FitResult, ArbScatter); pass the scatter back on the next block to reuse it.
    """
    from .certificates import certify_mode
    snapshot = stats.snapshot_id
    scatter = _current_scatter(stats, scatter, precision_bits)
    if scatter.snapshot_id != snapshot:
        raise ValueError('certified statistics do not match the observed prefix')
    if stats.n < stats.model.state_dim:
        return unavailable_fit(stats), scatter
    modes = propose_modes(stats, previous, deadline=deadline)
    invalid_bounds = False
    for h, mode in enumerate(modes):
        if deadline is not None and time.perf_counter() >= deadline:
            mode['status'] = 'deadline'
            continue
        box = stats.model.exact_definition['boxes'][h]
        try:
            result = certify_mode(scatter, box, stats.model.prior, candidate=mode['theta'],
                                  task='profile', max_cells=max_cells, gap_target=gap_target,
                                  deadline=deadline)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            mode['status'] = 'numeric_unresolved'
            mode['numeric_error'] = f'{type(exc).__name__}: {exc}'
            continue
        mode.update(J_global_lower=result.profile_lower, J_feasible_upper=result.profile_upper,
                    status=result.status, cells_used=result.cells_used, rigorous=result.rigorous)
        expected_region = tuple((Fraction(lo), Fraction(hi)) for lo, hi in box)
        lo, hi = result.profile_lower, result.profile_upper
        valid = (result.full_region_covered and result.region == expected_region and result.rigorous
                 and not (math.isnan(lo) or math.isnan(hi) or lo > hi))
        if result.candidate is None and math.isfinite(hi):
            valid = False
        if result.candidate is not None:
            point = _feasible_point(result.candidate, box, stats.model.param_dim)
            if point is not None:
                value = stats.profile(point)
                Q = stats.covariance(point)
                if math.isfinite(value) and np.isfinite(Q).all():
                    mode['theta'], mode['J_reference'], mode['Q_candidate'] = point, value, Q
                    _, mode['J_feasible_upper'] = scatter.evaluate_profile(point)
                else:
                    valid = False
            else:
                valid = False
        hi = mode['J_feasible_upper']
        valid = valid and not (math.isnan(hi) or lo > hi)
        mode['rigorous'] = valid
        if not valid:
            invalid_bounds = True
            mode['status'] = 'invalid_bounds_or_witness'
            mode['J_global_lower'], mode['J_feasible_upper'] = -math.inf, math.inf
        mode['gap'] = math.nextafter(mode['J_feasible_upper'] - mode['J_global_lower'], math.inf)
    finite = [mode for mode in modes if mode['theta'] is not None and math.isfinite(mode['J_reference'])]
    if not finite:
        return FitResult(None, None, None, math.inf, -math.inf, math.inf, modes,
                         'no_finite_candidate', snapshot), scatter
    witnessed = [mode for mode in finite if mode['rigorous'] and math.isfinite(mode['J_feasible_upper'])]
    winner = (min(witnessed, key=lambda mode: (mode['J_feasible_upper'], mode['label'])) if witnessed
              else min(finite, key=lambda mode: (mode['J_reference'], mode['label'])))
    theta = winner['theta']
    Q = stats.covariance(theta)
    candidate_valid = np.isfinite(np.asarray(theta, float)).all() and np.isfinite(Q).all() and np.array_equal(Q, Q.T)
    if candidate_valid:
        try:
            np.linalg.cholesky(Q)
        except np.linalg.LinAlgError:
            candidate_valid = False
    lower = min(mode['J_global_lower'] for mode in modes)
    upper = winner['J_feasible_upper']
    gap = math.nextafter(upper - lower, math.inf) if upper >= lower else math.inf
    verified = (not invalid_bounds and all(mode['rigorous'] for mode in modes) and candidate_valid
                and math.isfinite(lower) and math.isfinite(upper) and 0 <= gap <= gap_target)
    status = 'global_gap_verified' if verified else ('invalid_bounds_or_witness' if invalid_bounds else 'unresolved')
    return FitResult(winner['label'], theta, Q, upper, lower, gap, modes, status, snapshot,
                     candidate_valid=bool(candidate_valid)), scatter
