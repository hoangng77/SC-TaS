"""The planner: maximise the estimated rate D_hat(w) over the simplex (Section 4 and Appendix C.2).

    logdet: D(w) = H/2 inf_theta log det(I + Q^-1/2 sum_a w_a Gamma_a(theta) Q^-1/2)   (SC-TaS)
    trace:  D(w) = H/2 inf_theta tr(Q^-1 sum_a w_a Gamma_a(theta))                      (Known-Q)

with Gamma_a(theta) the mismatch second moment between the reference parameter and theta.
A cutting-plane exchange on floating values proposes w; Arb then verifies a lower bound on
D_hat(w) (branch-and-bound over the competing boxes) and an upper bound on max_w D_hat(w)
(a tangent plane of the inner minimum). The target is accepted if the gap is below eta_B.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import heapq
import itertools
import math
import time

import flint
import numpy as np
from scipy.optimize import linprog, minimize

from .verified import ball


class _Deadline(RuntimeError):
    pass


def _check_deadline(deadline):
    if deadline is not None and time.perf_counter() >= deadline:
        raise _Deadline('planning deadline reached')


def _outward(value, lower: bool):
    endpoint = value.lower() if lower else value.upper()
    converted = float(endpoint)
    if math.isnan(converted):
        return -math.inf if lower else math.inf
    return float(np.nextafter(converted, -np.inf if lower else np.inf))


def _dyadic_simplex(values, bits=40):
    """A point of the simplex with dyadic coordinates (exactly nonnegative, exactly summing to one)."""
    values = np.maximum(np.asarray(values, dtype=float), 0.)
    if not np.all(np.isfinite(values)) or values.sum() <= 0:
        values = np.ones(len(values))
    values = values / values.sum()
    denominator = 1 << bits
    scaled = values * denominator
    counts = np.floor(scaled).astype(np.int64)
    remainder = denominator - int(counts.sum())
    order = np.argsort(-(scaled - counts), kind="stable")
    for i in range(remainder):
        counts[order[i % len(order)]] += 1
    return counts.astype(float) / denominator


@dataclass
class PlanResult:
    w: np.ndarray
    lower: float = 0.
    upper: float = math.inf
    inner_upper: float = math.inf
    gap: float = math.inf
    status: str = "uncertified"
    acceptable: bool = False
    cells: int = 0
    adversaries: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


class VerifiedMoments:
    """Arb tensor T[a][i][j] = E[(1/H) sum_s Phi_s[:, i] Phi_s[:, j]^T] at the reference parameter.

    S1 has static features. For the plants, T is the Monte Carlo estimate at the box centre nearest
    the reference (FeatureModel.planning_tensor): the planner's bounds are then planning quantities,
    while the stopping certificate stays rigorous.
    """

    def __init__(self, model, reference_theta, reference_Q):
        self.arb, self.mat = flint.arb, flint.arb_mat
        self.model = model
        self.theta_exact = np.asarray([x if isinstance(x, Fraction) else Fraction.from_float(float(x))
                                       for x in reference_theta], dtype=object)
        self.theta = np.asarray(self.theta_exact, dtype=float)
        self.Q_array = np.asarray(reference_Q, dtype=float)
        self.d, self.p, self.K, self.H = model.state_dim, model.param_dim, model.num_actions, model.H
        if not np.array_equal(self.Q_array, self.Q_array.T):
            raise ValueError("reference Q must be exactly symmetric")
        self.Q = self.matrix(self.Q_array)
        for size in range(1, self.d + 1):        # Sylvester's criterion
            minor = self.mat([[self.Q[i, j] for j in range(size)] for i in range(size)])
            if not minor.det() > 0:
                raise ValueError("reference Q is not verified positive definite")
        self.Q_inv = self.Q.inv()
        self.Q_logdet = self.Q.det().log()
        self.tensor = self._compute()

    def matrix(self, values):
        values = np.asarray(values, dtype=object)
        if values.ndim == 1:
            values = values[:, None]
        return self.mat([[ball(x) for x in row] for row in values])

    def zero(self):
        return self.mat(self.d, self.d)

    def _compute(self):
        if getattr(self.model, 'planning_moments', None) is not None:
            T = self.model.planning_tensor(self.theta)          # T[a, i, k, j, l] = E[Phi[i,k] Phi[j,l]]
            return [[[self.mat([[ball(float(T[a, i, k, j, l])) for j in range(self.d)]
                                for i in range(self.d)])
                      for l in range(self.p)] for k in range(self.p)] for a in range(self.K)]
        static = self.model.exact_definition['static_features']
        if static is None:
            raise ValueError("the planner needs static features or attached planning moments")
        tensor = []
        for action in range(self.K):
            features = self.matrix(np.asarray(static)[action])
            vectors = [self.mat([[features[i, j]] for i in range(self.d)]) for j in range(self.p)]
            tensor.append([[vectors[i] * vectors[j].transpose() for j in range(self.p)] for i in range(self.p)])
        return tensor

    def floating_tensor(self):
        return np.array([[[[[float(self.tensor[a][i][j][r, c]) for c in range(self.d)] for r in range(self.d)]
                           for j in range(self.p)] for i in range(self.p)] for a in range(self.K)])

    def interval_theta(self, box):
        result = []
        for lo, hi in box:
            left, right = ball(lo), ball(hi)
            result.append((left + right) / 2 + self.arb(0, (right - left) / 2))
        return result

    def gamma(self, theta):
        differences = [ball(self.theta_exact[i]) - theta[i] for i in range(self.p)]
        result = []
        for action in range(self.K):
            total = self.zero()
            for i in range(self.p):
                for j in range(self.p):
                    total = total + self.tensor[action][i][j] * differences[i] * differences[j]
            result.append(total)
        return result

    def value_gradient(self, w, theta, objective, gradient=False):
        gamma = self.gamma(theta)
        combined = self.zero()
        for action, weight in enumerate(w):
            combined = combined + gamma[action] * self.arb(float(weight))
        factor = self.arb(self.H) / 2
        if objective == "trace":
            value = factor * (self.Q_inv * combined).trace()
            gradients = [factor * (self.Q_inv * item).trace() for item in gamma] if gradient else None
        else:
            matrix = self.Q + combined
            determinant = matrix.det()
            value = factor * (determinant.log() - self.Q_logdet) if determinant > 0 else None
            gradients = ([factor * (matrix.inv() * item).trace() for item in gamma]
                         if gradient and value is not None else None)
        return value, gradients

    def box_lower(self, w, box, objective):
        value, _ = self.value_gradient(w, self.interval_theta(box), objective)
        if value is None or not value.is_finite():
            return 0.                 # Gamma is PSD, so both criteria are nonnegative
        return max(0., _outward(value, True))

    def point_interval(self, w, theta, objective):
        value, _ = self.value_gradient(w, [ball(x) for x in theta], objective)
        if value is None or not value.is_finite():
            raise ArithmeticError("point evaluation failed")
        return max(0., _outward(value, True)), _outward(value, False)


def _boundary_boxes(boxes, reference_theta):
    """Faces of the competing boxes; enough because Gamma_a(t v) = t^2 Gamma_a(v) makes both
    criteria nondecreasing along every ray leaving the reference parameter."""
    result = []
    reference_theta = np.array([t if isinstance(t, Fraction) else Fraction.from_float(float(t))
                                for t in reference_theta], dtype=object)
    for box in boxes:
        if np.all((reference_theta >= box[:, 0]) & (reference_theta <= box[:, 1])):
            # the reference lies in a competing box: the information is zero there
            result.append(np.column_stack([reference_theta, reference_theta]))
            continue
        for axis in range(len(reference_theta)):
            for side in (0, 1):
                edge = box.copy()
                edge[axis] = box[axis, side]
                result.append(edge)
    return result


def _feasible_exact(theta, boxes):
    """Nearest point of the exact (rational) competing boxes to a floating candidate."""
    theta = np.asarray(theta, dtype=object)
    candidates = []
    for box in boxes:
        projected = np.array([min(max(Fraction(value), lo), hi)
                              for value, (lo, hi) in zip(theta, box)], dtype=object)
        distance = float(np.linalg.norm(np.asarray(projected, float) - np.asarray(theta, float)))
        candidates.append((distance, projected))
    return min(candidates, key=lambda item: item[0])[1]


def _inner_verified(moments, w, boxes, objective, tolerance, max_cells, candidates=(), deadline=None):
    """Verified bounds on D_hat(w) = min over the competing boxes, by branch-and-bound on their faces.

    Returns (lower, upper, minimising theta, cells evaluated).
    """
    heap, serial, evaluations = [], itertools.count(), 0
    best_upper, best_theta = math.inf, None
    for theta in candidates:
        theta = _feasible_exact(theta, boxes)
        _, upper = moments.point_interval(w, theta, objective)
        if upper < best_upper:
            best_upper, best_theta = upper, np.asarray(theta).copy()
    for box in _boundary_boxes(boxes, moments.theta_exact):
        center = np.mean(box, axis=1)
        _, upper = moments.point_interval(w, center, objective)
        if upper < best_upper:
            best_upper, best_theta = upper, center
        lower = moments.box_lower(w, box, objective)
        heapq.heappush(heap, (lower, next(serial), box))
        evaluations += 1
    while heap and evaluations < max_cells:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        lower = heap[0][0]
        if best_upper - lower <= tolerance:
            break
        lower, _, box = heapq.heappop(heap)
        if lower >= best_upper:
            continue
        widths = box[:, 1] - box[:, 0]
        axis = int(np.argmax(widths))
        split = box[axis, 0] + widths[axis] / 2
        if split <= box[axis, 0] or split >= box[axis, 1]:
            heapq.heappush(heap, (lower, next(serial), box))
            break
        for lo, hi in ((box[axis, 0], split), (split, box[axis, 1])):
            child = box.copy()
            child[axis] = [lo, hi]
            center = np.mean(child, axis=1)
            _, upper = moments.point_interval(w, center, objective)
            if upper < best_upper:
                best_upper, best_theta = upper, center
            child_lower = moments.box_lower(w, child, objective)
            heapq.heappush(heap, (child_lower, next(serial), child))
            evaluations += 1
    lower = min(best_upper, heap[0][0]) if heap else best_upper
    return lower, best_upper, best_theta, evaluations


class _FloatGame:
    """Floating version of the planning game, used only to propose w and the hardest competitors."""

    def __init__(self, tensor, reference_theta, Q, H, objective):
        self.tensor, self.theta, self.Q, self.H, self.objective = tensor, reference_theta, Q, H, objective
        self.Qinv = np.linalg.inv(Q)
        self.ldQ = np.linalg.slogdet(Q)[1]

    def gamma(self, theta):
        diff = self.theta - np.asarray(theta)
        return np.einsum("i,j,aijrs->ars", diff, diff, self.tensor)

    def value_gradient(self, w, theta):
        gammas = self.gamma(theta)
        if self.objective == "trace":
            gradient = self.H / 2 * np.einsum("ij,aji->a", self.Qinv, gammas)
            return float(w @ gradient), gradient
        matrix = self.Q + np.einsum("a,aij->ij", w, gammas)
        value = self.H / 2 * (np.linalg.slogdet(matrix)[1] - self.ldQ)
        gradient = self.H / 2 * np.einsum("ij,aji->a", np.linalg.inv(matrix), gammas)
        return float(value), gradient

    def solve_pool(self, pool, initial, deadline=None):
        """max_w min over the competitor pool (an LP for the trace rate, SLSQP for log-det)."""
        _check_deadline(deadline)
        K = len(initial)
        if self.objective == "trace":
            gradients = np.array([self.value_gradient(initial, t)[1] for t in pool])
            result = linprog(np.r_[np.zeros(K), -1.],
                A_ub=np.column_stack([-gradients, np.ones(len(pool))]), b_ub=np.zeros(len(pool)),
                A_eq=np.array([np.r_[np.ones(K), 0.]]), b_eq=[1.],
                bounds=[(0, 1)] * K + [(None, None)], method="highs")
            return _dyadic_simplex(result.x[:K]) if result.success else initial
        def constraints(x):
            return np.array([self.value_gradient(x[:K], theta)[0] - x[-1] for theta in pool])
        def jacobian(x):
            return np.array([np.r_[self.value_gradient(x[:K], theta)[1], -1.] for theta in pool])
        x0 = np.r_[initial, min(self.value_gradient(initial, t)[0] for t in pool)]
        result = minimize(lambda x: -x[-1], x0, jac=lambda x: np.r_[np.zeros(K), -1.],
            method="SLSQP", bounds=[(0., 1.)] * K + [(None, None)],
            constraints=[{"type": "eq", "fun": lambda x: x[:K].sum() - 1.,
                          "jac": lambda x: np.r_[np.ones(K), 0.]},
                         {"type": "ineq", "fun": constraints, "jac": jacobian}],
            callback=lambda x: _check_deadline(deadline),
            options={"ftol": 1e-11, "maxiter": 150})
        return _dyadic_simplex(result.x[:K]) if np.all(np.isfinite(result.x[:K])) else initial

    def local_adversaries(self, w, boxes, deadline=None):
        """Hardest competitor in each box for the current w (L-BFGS-B from the centre and corners)."""
        result = []
        for box in boxes:
            starts = [np.mean(box, axis=1)] + [np.array(v) for v in itertools.product(*box)]
            candidates = []
            for start in starts:
                _check_deadline(deadline)
                fit = minimize(lambda theta: self.value_gradient(w, theta)[0], start,
                    method="L-BFGS-B", bounds=box.tolist(), callback=lambda x: _check_deadline(deadline),
                    options={"ftol": 1e-12, "maxiter": 80})
                point = np.clip(fit.x, box[:, 0], box[:, 1])
                candidates.append(point)
            result.append(min(candidates, key=lambda theta: self.value_gradient(w, theta)[0]))
        return result


def _tangent_upper(moments, game, w, pool, objective, exact_boxes):
    """Verified upper bound on max_w D_hat(w). For any mixture lambda over competitors, the lambda-average
    of their (concave) rates bounds the inner minimum from above, and so does its tangent plane at w."""
    values, gradients = zip(*(game.value_gradient(w, theta) for theta in pool))
    values, gradients = np.array(values), np.array(gradients)
    intercepts = values - gradients @ w
    size = len(pool)
    result = linprog(np.r_[intercepts, 1.],
        A_ub=np.column_stack([gradients.T, -np.ones(len(w))]), b_ub=np.zeros(len(w)),
        A_eq=np.array([np.r_[np.ones(size), 0.]]), b_eq=[1.],
        bounds=[(0., 1.)] * size + [(None, None)], method="highs")
    lam = _dyadic_simplex(result.x[:size] if result.success else np.ones(size))
    arb = moments.arb
    total, total_gradient = arb(0), [arb(0) for _ in w]
    for theta, weight in zip(pool, lam):
        if weight == 0:
            continue
        exact_theta = _feasible_exact(theta, exact_boxes)
        value, gradient = moments.value_gradient(w, [ball(x) for x in exact_theta], objective, True)
        if value is None or gradient is None:
            raise ArithmeticError("adversary tangent evaluation failed")
        if not value.is_finite() or not all(g.is_finite() for g in gradient):
            raise ArithmeticError("adversary tangent has a nonfinite interval")
        total += arb(float(weight)) * value
        for action in range(len(w)):
            total_gradient[action] += arb(float(weight)) * gradient[action]
    intercept = total
    for action, weight in enumerate(w):
        intercept -= total_gradient[action] * arb(float(weight))
    upper = max(_outward(intercept + gradient, False) for gradient in total_gradient)
    return upper, lam


def plan_allocation(model, reference_theta, reference_Q, mode_index, objective="logdet",
                    tolerance=.05, max_cells=2000, max_exchange=8, precision=128, deadline=None):
    """Maximise D_hat(w) for the fitted hypothesis `mode_index` at the reference pair (theta, Q).

    `lower` bounds D_hat(w) at the returned w, `upper` bounds max_w D_hat(w); the result is
    `acceptable` when upper - lower <= tolerance (eta_B in the paper).
    """
    if objective not in ("logdet", "trace"):
        raise ValueError("objective must be logdet or trace")
    w = _dyadic_simplex(np.ones(model.num_actions))
    boxes = [np.array(b, dtype=float) for i, b in enumerate(model.boxes) if i != mode_index]
    exact_boxes = [np.array(b, dtype=object) for i, b in enumerate(model.exact_definition['boxes'])
                   if i != mode_index]
    with flint.ctx.workprec(precision):
        try:
            moments = VerifiedMoments(model, reference_theta, reference_Q)
            game = _FloatGame(moments.floating_tensor(), moments.theta, moments.Q_array, model.H, objective)
            pool = []
            for box in boxes:
                pool += [np.mean(box, axis=1)] + [np.array(v) for v in itertools.product(*box)]
            iterations = 0
            for iteration in range(max_exchange):
                try:
                    w = game.solve_pool(pool, w, deadline)
                    proposed = game.local_adversaries(w, boxes, deadline)
                except _Deadline:
                    break
                old = min(game.value_gradient(w, theta)[0] for theta in pool)
                new = min(game.value_gradient(w, theta)[0] for theta in proposed)
                pool += [theta for theta in proposed if not any(np.array_equal(theta, p) for p in pool)]
                iterations = iteration + 1
                if old - new <= tolerance / 8:
                    break
            lower, inner_upper, theta, cells = _inner_verified(moments, w, exact_boxes, objective,
                                                             tolerance / 2, max_cells, pool, deadline)
            if theta is not None:
                pool.append(np.asarray(theta, float))
            upper, lam = _tangent_upper(moments, game, w, pool, objective, exact_boxes)
            if not all(math.isfinite(value) for value in (lower, inner_upper, upper)):
                raise ArithmeticError("nonfinite bounds")
            if upper < lower:
                raise ArithmeticError("inconsistent bounds")
            gap = max(0., float(np.nextafter(upper - lower, np.inf)))
            return PlanResult(w=w, lower=lower, upper=upper, inner_upper=inner_upper, gap=gap,
                              status="global_gap_verified" if gap <= tolerance else "budget_exhausted",
                              acceptable=gap <= tolerance, cells=cells,
                              adversaries=[{"theta": p.tolist(), "weight": float(l)}
                                           for p, l in zip(pool, lam) if l > 0],
                              diagnostics={"objective": objective, "exchange_iterations": iterations})
        except (ArithmeticError, ValueError, ZeroDivisionError, OverflowError, np.linalg.LinAlgError) as error:
            return PlanResult(w=w, status="numerical_failure", diagnostics={"reason": str(error)})
