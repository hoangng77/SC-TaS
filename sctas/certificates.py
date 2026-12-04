"""Certified bounds on the profile likelihood and the Pi_h-averaged likelihood over a parameter box.

Every quantity that enters a bound is computed in Arb from the stored observations. Floating
optimizers only propose points. The box is refined by branch-and-bound; each cell encloses the
scatter S(theta), and a verified Taylor bound on log det tightens the profile and the
inverse-Wishart mixture terms (Appendix C.1 and C.4).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import heapq
import math
import time
from typing import Any

import numpy as np

from .verified import arb, arb_mat, ctx, ball, rational, matrix, identity, norm_bound, trace, lower_float, upper_float


@dataclass(frozen=True)
class IWPrior:
    """Finite mixture of inverse-Wishart(nu, q I) laws; nu = d + 2 by default."""
    scales: tuple = (1,)
    weights: tuple | None = None
    nu: int | None = None

    def components(self, d):
        scales = tuple(rational(x) for x in self.scales)
        weights = (tuple(Fraction(1, len(scales)) for _ in scales) if self.weights is None
                   else tuple(rational(x) for x in self.weights))
        if not scales or len(scales) != len(weights) or any(x <= 0 for x in scales):
            raise ValueError('IW scales must be positive and match the weights')
        if any(x <= 0 for x in weights) or sum(weights) != 1:
            raise ValueError('IW weights must be positive and sum to one')
        nu = d + 2 if self.nu is None else self.nu
        if nu <= d - 1:
            raise ValueError('a proper inverse-Wishart law needs nu > d - 1')
        return scales, weights, nu


def prior_from_config(prior):
    if prior is None:
        return IWPrior()
    if isinstance(prior, IWPrior):
        return prior
    scales = prior.get('component_scales', prior.get('scales', [prior.get('scale', 1)]))
    weights = prior.get('weights')
    return IWPrior(tuple(Fraction(str(x)) for x in scales),
                   None if weights is None else tuple(Fraction(str(x)) for x in weights),
                   prior.get('nu'))


class ArbScatter:
    """Sufficient statistics R0, R1, R2 (see stats.py) accumulated in Arb from exact features."""

    def __init__(self, state_dim, param_dim, precision_bits=128):
        self.d, self.p, self.n = int(state_dim), int(param_dim), 0
        if self.p not in (1, 2) or self.d < 1:
            raise ValueError('supported: p = 1 or 2')
        self.precision_bits = int(precision_bits)
        self.blocks = 0
        self.R0 = arb_mat(self.d, self.d)
        self.R1 = [arb_mat(self.d, self.d) for _ in range(self.p)]
        self.R2 = [[arb_mat(self.d, self.d) for _ in range(self.p)] for _ in range(self.p)]

    @property
    def snapshot_id(self):
        return (self.blocks, self.n)

    @classmethod
    def from_blocks(cls, model, blocks, precision_bits=128):
        result = cls(model.state_dim, model.param_dim, precision_bits)
        for block in blocks:
            result.add_block(model, block)
        return result

    def add_block(self, model, block):
        offsets, features = [], []
        for state, control in zip(block.x, block.u):
            f0, phi = model.exact_base_and_features(state, control, block.action)
            offsets.append(f0)
            features.append(phi)
        self.add_data(np.array(block.x_next, copy=True), features, offsets)
        self.blocks += 1

    def add_data(self, y, features, offsets):
        y, features = np.asarray(y, dtype=object), np.asarray(features, dtype=object)
        offsets = np.asarray(offsets, dtype=object)
        if y.ndim != 2 or y.shape[1] != self.d or features.shape != (len(y), self.d, self.p):
            raise ValueError('regression dimensions do not match the statistic')
        with ctx.workprec(self.precision_bits):
            Y = arb_mat([[ball(y[t, i]) - ball(offsets[t, i]) for i in range(self.d)] for t in range(len(y))])
            F = [matrix(features[:, :, j]) for j in range(self.p)]
            if any(not mat[t, i].is_finite() for mat in [Y, *F]
                   for t in range(len(y)) for i in range(self.d)):
                raise ValueError('observations and features must be finite')
            self.R0 += Y.transpose() * Y
            for j in range(self.p):
                self.R1[j] += Y.transpose() * F[j]
                for k in range(self.p):
                    self.R2[j][k] += F[j].transpose() * F[k]
        self.n += len(y)

    def scatter(self, theta):
        theta = [ball(x) for x in theta]
        if len(theta) != self.p or any(not x.is_finite() for x in theta):
            raise ValueError('expected one finite value per parameter')
        S = arb_mat(self.R0)
        for j in range(self.p):
            S -= (self.R1[j] + self.R1[j].transpose()) * theta[j]
            for k in range(self.p):
                S += self.R2[j][k] * (theta[j] * theta[k])
        return S

    def derivatives(self, theta):
        result = []
        for j in range(self.p):
            derivative = -(self.R1[j] + self.R1[j].transpose())
            for k in range(self.p):
                derivative += (self.R2[j][k] + self.R2[k][j]) * ball(theta[k])
            result.append(derivative)
        return result

    def evaluate_profile(self, theta):
        """Enclosure of the profile at one point, or (-inf, inf) if it cannot be resolved."""
        with ctx.workprec(self.precision_bits):
            if self.n == 0:
                return (0.0, 0.0)
            det = self.scatter(theta).det()
            if self.n < self.d or not det > 0:
                return (-math.inf, math.inf)
            value = _profile_from_logdet(det.log(), self.n, self.d)
            return (lower_float(value), upper_float(value))


def _profile_from_logdet(logdet, n, d):
    return (arb(n * d) / 2 * ((2 * arb.pi()).log() + 1)
            + arb(n) / 2 * (logdet - d * arb(n).log()))


def _log_multigamma(a, d):
    return arb(d * (d - 1)) / 4 * arb.pi().log() + sum(
        ((a - arb(j) / 2).lgamma() for j in range(d)), arb(0))


def _iw_constants(n, d, prior):
    scales, weights, nu = prior.components(d)
    exponent = arb(nu + n) / 2
    common = (-arb(n * d) / 2 * arb.pi().log()
              + _log_multigamma(exponent, d) - _log_multigamma(arb(nu) / 2, d))
    return [(ball(q), ball(w), common + arb(nu * d) / 2 * ball(q).log(), exponent)
            for q, w in zip(scales, weights)]


@dataclass
class ModeCertificate:
    profile_lower: float
    profile_upper: float
    log_mixture_lower: float
    log_mixture_upper: float
    profile_gap: float
    mixture_gap: float
    status: str
    rigorous: bool
    cells: int
    evaluations: int
    seconds: float
    theta_candidate: list | None
    snapshot_id: Any = None
    support_bound: str = 'full_integral'
    profile_status: str = 'unresolved'
    mixture_status: str = 'not_requested'
    full_region_covered: bool = True
    region: tuple | None = None
    termination_reason: str = 'completed'

    @property
    def candidate(self):
        return self.theta_candidate

    @property
    def cells_used(self):
        return self.cells


@dataclass
class _Cell:
    bounds: tuple
    lower: Any
    upper: Any
    g_lower: Any
    g_upper: Any
    volume: Any
    center: tuple


def _cell_box(box, p):
    box = np.asarray(box, dtype=object)
    if box.shape == (2,) and p == 1:
        box = box.reshape(1, 2)
    if box.shape != (p, 2):
        raise ValueError('Expected a (p,2) parameter box')
    bounds = tuple((rational(lo), rational(hi)) for lo, hi in box)
    if any(lo > hi for lo, hi in bounds):
        raise ValueError('Parameter boxes must be nonempty')
    return bounds


def _free_volume(bounds):
    """Lebesgue volume in free coordinates (Dirac mass for fixed ones)."""
    return math.prod(hi - lo for lo, hi in bounds if lo < hi)


def _export_candidate(theta, bounds):
    """Binary64 free coordinates; fixed coordinates retain their exact value."""
    output = []
    for x, (lo, hi) in zip(theta, bounds):
        if lo == hi:
            output.append(lo)
            continue
        value = float(x)
        if not math.isfinite(value):
            return None
        if Fraction(value) < lo:
            value = math.nextafter(value, math.inf)
        if Fraction(value) > hi:
            value = math.nextafter(value, -math.inf)
        if not lo <= Fraction(value) <= hi:
            return None
        output.append(value)
    return output


def _taylor_logdet(center_matrix, derivatives, hess_norms, derivative_norms, radii, omega):
    """log det at the cell centre and a verified bound on its variation over the cell; None on failure.

    The scatter is PSD by construction, so a positive centre determinant proves it is SPD.
    Weyl's inequality with ||inverse||_inf bounds the smallest eigenvalue over the cell.
    The same argument applies to qI + S.
    """
    determinant = center_matrix.det()
    if not determinant > 0:
        return None
    try:
        inverse = center_matrix.inv()
    except (ZeroDivisionError, ValueError):
        return None
    invnorm = norm_bound(inverse)
    if not invnorm.is_finite() or not invnorm > 0:
        return None
    lam = (1 / invnorm - omega).lower()
    if not lam > 0:
        return None
    d, p = center_matrix.nrows(), len(radii)
    gradient = [trace(inverse * derivative) for derivative in derivatives]
    error = sum((g.abs_upper() * h for g, h in zip(gradient, radii)), arb(0))
    for j in range(p):
        for k in range(p):
            hessian = d * (hess_norms[j][k] / lam + derivative_norms[j] * derivative_norms[k] / (lam * lam))
            error += hessian * radii[j] * radii[k] / 2
    # the first-order perturbation bound d * omega / lam is valid on its own
    error = error.upper().min((d * omega / lam).upper())
    return determinant.log(), error.upper()


def _evaluate_cell(stats, bounds, constants, want_mixture, use_taylor=True):
    p, d, n = stats.p, stats.d, stats.n
    center = tuple((lo + hi) / 2 for lo, hi in bounds)
    radii = [ball((hi - lo) / 2) for lo, hi in bounds]
    u = [arb(0, h.upper()) for h in radii]
    S0 = stats.scatter(center)
    derivatives = stats.derivatives(center)
    difference = arb_mat(d, d)
    for j in range(p):
        difference += derivatives[j] * u[j]
        for k in range(p):
            # u_j * u_k rather than a power: valid for intervals containing zero.
            difference += stats.R2[j][k] * (u[j] * u[k])
    S = S0 + difference
    determinant = S.det()
    low, high = arb('-inf'), arb('inf')
    if n == 0:
        low = high = arb(0)
    elif n >= d:
        if determinant > 0:
            low = _profile_from_logdet(determinant.log(), n, d).lower()
        center_det = S0.det()
        if center_det > 0:
            high = _profile_from_logdet(center_det.log(), n, d).upper()

    omega = norm_bound(difference)
    hess_norms = [[norm_bound(stats.R2[j][k] + stats.R2[k][j]) for k in range(p)] for j in range(p)]
    derivative_norms = []
    for j in range(p):
        Sj = arb_mat(derivatives[j])
        for k in range(p):
            Sj += (stats.R2[j][k] + stats.R2[k][j]) * u[k]
        derivative_norms.append(norm_bound(Sj))
    if use_taylor and n >= d and n > 0:
        taylor = _taylor_logdet(S0, derivatives, hess_norms, derivative_norms, radii, omega)
        if taylor is not None:
            logdet, error = taylor
            low = low.max((_profile_from_logdet(logdet, n, d) - arb(n) / 2 * error).lower())

    g_lower, g_upper = arb(0), arb(0)
    if want_mixture:
        if n == 0:
            g_lower = g_upper = arb(1)
        else:
            for q, w, constant, exponent in constants:
                T = S + identity(d) * q
                detT = T.det()
                # S is PSD, so det(qI + S) >= q^d; Hadamard's inequality gives a finite upper bound.
                det_lower = (q ** d).lower()
                if detT.is_finite():
                    det_lower = det_lower.max(detT.lower())
                det_upper = arb(1)
                for i in range(d):
                    det_upper *= T[i, i].upper()
                if detT.is_finite():
                    det_upper = det_upper.upper().min(detT.upper())
                log_low = (constant - exponent * det_upper.log()).lower()
                log_high = (constant - exponent * det_lower.log()).upper()
                if use_taylor:
                    taylor = _taylor_logdet(S0 + identity(d) * q, derivatives, hess_norms, derivative_norms, radii, omega)
                    if taylor is not None:
                        logdet, error = taylor
                        center_logg = constant - exponent * logdet
                        log_low = log_low.max((center_logg - exponent * error).lower())
                        log_high = log_high.min((center_logg + exponent * error).upper())
                g_lower += w * log_low.exp()
                g_upper += w * log_high.exp()
    volume = ball(_free_volume(bounds))
    return _Cell(bounds, low, high, g_lower.lower(), g_upper.upper(), volume, center)


def certify_mode(stats, box, prior=None, *, candidate=None, max_cells=512,
                 gap_target=.02, task='both', max_seconds=None, use_taylor=True,
                 deadline=None):
    """Bounds over the whole box; an exhausted budget returns valid but looser bounds.

    task='profile' bounds inf_theta J(theta, Q_hat(theta)) (fit admission); task='mixture'
    bounds log of the Pi_h-averaged likelihood (stopping). max_cells caps the retained cells.
    """
    started = time.perf_counter()
    if (task not in ('profile', 'mixture', 'both') or isinstance(max_cells, bool)
            or not isinstance(max_cells, (int, np.integer)) or max_cells < 1
            or not math.isfinite(gap_target) or gap_target <= 0):
        raise ValueError('Invalid task, budget or gap target')
    if max_seconds is not None:
        if not math.isfinite(max_seconds) or max_seconds < 0:
            raise ValueError('max_seconds must be finite and nonnegative')
        deadline = min(started + max_seconds, deadline) if deadline is not None else started + max_seconds
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('deadline must be finite')
    bounds = _cell_box(box, stats.p)
    want_mixture = task != 'profile'
    # The profile does not depend on the prior.
    prior = prior_from_config(prior) if want_mixture else None
    free_axes = [j for j, (lo, hi) in enumerate(bounds) if lo < hi]
    with ctx.workprec(stats.precision_bits):
        constants = _iw_constants(stats.n, stats.d, prior) if want_mixture else []
        whole_volume = ball(_free_volume(bounds))
        cells, min_heap, mix_heap = {}, [], []
        sequence, evaluations = 0, 0
        best_upper, best_theta = arb('inf'), None
        integral_low, integral_high = arb(0), arb(0)

        def insert(cell):
            nonlocal sequence, evaluations, best_upper, best_theta, integral_low, integral_high
            sequence += 1
            evaluations += 1
            cells[sequence] = cell
            heapq.heappush(min_heap, (lower_float(cell.lower), sequence))
            if cell.upper < best_upper:
                theta_float = _export_candidate(cell.center, bounds)
                if theta_float is not None:
                    # re-verify the exported binary64 point, not the rational centre
                    _, verified_upper = stats.evaluate_profile(theta_float)
                    if math.isfinite(verified_upper) and arb(verified_upper) < best_upper:
                        best_upper, best_theta = arb(verified_upper), theta_float
            if want_mixture:
                integral_low += cell.volume * cell.g_lower
                integral_high += cell.volume * cell.g_upper
                mass_gap = cell.volume * (cell.g_upper - cell.g_lower)
                priority = upper_float(mass_gap.log()) if mass_gap > 0 else -math.inf
                heapq.heappush(mix_heap, (-priority, sequence))

        insert(_evaluate_cell(stats, bounds, constants, want_mixture, use_taylor))
        if candidate is not None:
            theta = tuple(rational(x) for x in candidate)
            if len(theta) != stats.p or any(not lo <= x <= hi for x, (lo, hi) in zip(theta, bounds)):
                raise ValueError('The proposed feasible point lies outside this mode')
            theta_float = _export_candidate(theta, bounds)
            if theta_float is not None:
                _, upper = stats.evaluate_profile(theta_float)
                if math.isfinite(upper) and arb(upper) < best_upper:
                    best_upper, best_theta = arb(upper), theta_float

        while True:
            while min_heap and min_heap[0][1] not in cells:
                heapq.heappop(min_heap)
            # heap keys are rounded down, so they are valid lower bounds themselves
            profile_lower = arb(min_heap[0][0])
            profile_gap = upper_float(best_upper - profile_lower) if best_upper.is_finite() and profile_lower.is_finite() else math.inf
            if want_mixture:
                a_low = (integral_low / whole_volume).log().lower()
                a_high = (integral_high / whole_volume).log().upper()
                mixture_gap = upper_float(a_high - a_low)
            else:
                a_low, a_high, mixture_gap = arb('-inf'), arb('inf'), math.inf
            if profile_gap < 0 or mixture_gap < 0:
                raise ArithmeticError('Inverted strict bounds')
            profile_done = math.isfinite(profile_gap) and profile_gap <= gap_target
            mixture_done = math.isfinite(mixture_gap) and mixture_gap <= gap_target
            done = ((task == 'profile' or mixture_done) and (task == 'mixture' or profile_done))
            expired = deadline is not None and time.perf_counter() >= deadline
            if done or len(cells) >= max_cells or expired or not free_axes:
                reason = ('accuracy_target_met' if done else 'deadline' if expired else
                          'fixed_point' if not free_axes else 'cell_budget')
                break
            # n < d: the profile is -inf on every cell, refinement cannot help
            if task == 'profile' and 0 < stats.n < stats.d:
                reason = 'rank_deficient_sample_count'
                break
            if task == 'profile' or (task == 'both' and not profile_done and evaluations % 4 != 3):
                selected = min_heap[0][1]
            else:
                while mix_heap and mix_heap[0][1] not in cells:
                    heapq.heappop(mix_heap)
                selected = mix_heap[0][1]
            parent = cells.pop(selected)
            if want_mixture:
                integral_low -= parent.volume * parent.g_lower
                integral_high -= parent.volume * parent.g_upper
            widths = {j: (parent.bounds[j][1] - parent.bounds[j][0]) /
                      (bounds[j][1] - bounds[j][0]) for j in free_axes}
            axis = max(free_axes, key=lambda j: widths[j])
            lo, hi = parent.bounds[axis]
            mid = (lo + hi) / 2
            for subinterval in ((lo, mid), (mid, hi)):
                child_bounds = list(parent.bounds)
                child_bounds[axis] = subinterval
                child = _evaluate_cell(stats, tuple(child_bounds), constants, want_mixture, use_taylor)
                # parent bounds also hold on the children; intersect to keep refinement monotone
                child.lower = child.lower.max(parent.lower)
                if want_mixture:
                    child.g_lower = child.g_lower.max(parent.g_lower)
                    child.g_upper = child.g_upper.min(parent.g_upper)
                insert(child)

        pl, pu = lower_float(profile_lower), upper_float(best_upper)
        al, au = lower_float(a_low), upper_float(a_high)
        if any(math.isnan(x) for x in (pl, pu, al, au)) or pl > pu or al > au:
            raise ArithmeticError('Invalid strict interval export')
        profile_status = 'global_gap_verified' if profile_done else ('valid_loose' if math.isfinite(pl) else 'unresolved')
        mixture_status = ('gap_verified' if mixture_done else 'valid_loose') if want_mixture else 'not_requested'
        status = 'gap_verified' if done else ('valid_loose' if (math.isfinite(pl) or task == 'mixture') else 'unresolved')
        return ModeCertificate(pl, pu, al, au, profile_gap, mixture_gap, status, True,
                               len(cells), evaluations, time.perf_counter()-started,
                               best_theta, stats.snapshot_id, profile_status=profile_status,
                               mixture_status=mixture_status, region=bounds,
                               termination_reason=reason)


def combine_evidence(log_mixture_lower, rival_profile_lowers, *, delta=None, log_inv_delta=None):
    """Z_lower = log-mixture lower bound + min over rivals of the profile lower bound, eq. (10).

    Returns (Z_lower, upper bound on beta = log((M - 1)/delta), Z_lower > beta).
    """
    rivals = list(rival_profile_lowers)
    if not rivals or (delta is None) == (log_inv_delta is None):
        raise ValueError('Provide rivals and exactly one confidence parameter')
    with ctx.workprec(128):
        lower = ball(log_mixture_lower) + min(ball(x) for x in rivals)
        if delta is not None:
            if not 0 < delta < 1:
                raise ValueError('Expected 0<delta<1')
            threshold = arb(len(rivals)).log() - ball(delta).log()
        else:
            if not math.isfinite(log_inv_delta) or not log_inv_delta > 0:
                raise ValueError('Expected a positive log_inv_delta')
            threshold = arb(len(rivals)).log() + ball(log_inv_delta)
        lo, hi = lower_float(lower), upper_float(threshold)
        return lo, hi, lo > hi
