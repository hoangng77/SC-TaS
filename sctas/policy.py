"""Algorithm 1: joint estimation, tracking and certified stopping, driven only by the observed history."""
from __future__ import annotations

import copy
import math
import time
from fractions import Fraction

import numpy as np

from .estimation import fit_all_modes, unavailable_fit
from .stats import SufficientStats
from .tracking import CTracking

# allocation rule -> planning objective; all rules share the fit, the certificate and the tracking
OBJECTIVES = {"P1": "logdet", "P2": "trace", "P3": "uniform"}


class Policy:
    """One run of Algorithm 1.

    method: "P1" (SC-TaS, log-det rate), "P2" (Known-Q, trace rate) or "P3" (uniform).
    Stops at the first block whose certificate Z_lower exceeds log((M - 1)/delta).

    skip_thresholds: optional list of log(1/delta) levels. The certificate is then skipped on blocks
    where even the upper bound -J_lower(h) + min_g J_upper(g) of the evidence (available from the
    fit) stays below the smallest level not yet crossed. This cannot change the first crossing of
    any listed level, and it makes long runs several times faster.
    """

    def __init__(self, model, method="P1", *, max_cells=512, oracle_max_cells=512, fit_gap=.05,
                 certificate_gap=.05, delta=None, log_inv_delta=None, precision_bits=128,
                 skip_thresholds=None):
        if method not in OBJECTIVES:
            raise ValueError(f"unknown allocation rule {method}")
        if (delta is None) == (log_inv_delta is None):
            raise ValueError("give exactly one of delta and log_inv_delta")
        self.model, self.method, self.objective = model, method, OBJECTIVES[method]
        self.max_cells, self.oracle_max_cells = max_cells, oracle_max_cells
        self.fit_gap, self.certificate_gap = fit_gap, certificate_gap
        self.delta, self.log_inv_delta = delta, log_inv_delta
        self.precision_bits = int(precision_bits)
        self.stats = SufficientStats(model)
        self.tracking = CTracking(model.num_actions)
        self.fit = unavailable_fit(self.stats)
        self.arb_scatter = None
        self.first_stop_B = self.first_label = None
        self.rows = []
        self.timers = {"fit": 0.0, "oracle": 0.0, "certificate": 0.0}
        self._plan = None
        self._pending_levels = None
        if skip_thresholds is not None:
            own = log_inv_delta if log_inv_delta is not None else -math.log(delta)
            rivals = max(model.num_modes - 1, 1)
            self._pending_levels = sorted({math.log(rivals) + float(L) for L in list(skip_thresholds) + [own]})

    @property
    def B(self):
        return len(self.stats.blocks)

    def _target(self):
        """Target allocation for the next block, plus a record of where it came from."""
        uniform = np.full(self.model.num_actions, 1 / self.model.num_actions)
        if self.B < self.model.initialization_blocks:
            return uniform, {'planning_source': 'initialization', 'allocation_source': 'uniform'}, True
        if self.objective == "uniform":
            return uniform, {'planning_source': 'uniform_policy', 'allocation_source': 'uniform'}, True
        if not self.fit.available:
            return uniform, {'planning_source': 'fit_fallback', 'allocation_source': 'uniform'}, True
        from .planner import plan_allocation
        theta, Q, label = self.fit.theta.copy(), self.fit.Q.copy(), int(self.fit.label)
        plan = plan_allocation(self.model, theta, Q, label, objective=self.objective,
                               tolerance=.05 / (self.B + 1), max_cells=self.oracle_max_cells,
                               precision=self.precision_bits)
        info = {'planning_source': f'accepted_{self.objective}_proposal' if plan.acceptable else 'oracle_fallback',
                'allocation_source': 'plugin' if plan.acceptable else 'uniform',
                'consumed_theta': theta, 'consumed_Q': Q, 'consumed_label': label,
                'oracle_status': plan.status, 'oracle_gap': plan.gap, 'oracle_lower': plan.lower,
                'oracle_upper': plan.upper, 'oracle_target_w': np.asarray(plan.w).copy()}
        return (np.asarray(plan.w) if plan.acceptable else uniform), info, True

    def choose_action(self):
        started = time.perf_counter()
        target, info, projection = self._target()
        elapsed = time.perf_counter() - started
        self.timers["oracle"] += elapsed
        action, projected = self.tracking.submit(target, projection)
        self._plan = {"target": np.asarray(target).copy(), "projected_target": projected.copy(),
                      "oracle_seconds": elapsed, **info}
        return action

    def _skip_certificate(self, certificate):
        if self._pending_levels is None:
            return False
        if not self._pending_levels:
            certificate.update(status="skipped_all_thresholds_crossed")
            return True
        h = self.fit.label
        try:
            champion = next(m for m in self.fit.per_mode if m["label"] == h)
            upper = -float(champion["J_global_lower"]) + min(
                float(m["J_feasible_upper"]) for m in self.fit.per_mode if m["label"] != h)
        except (StopIteration, ValueError, TypeError, KeyError):
            return False
        if not math.isfinite(upper):
            return False
        if upper + 1e-9 + 1e-9 * abs(upper) < min(self._pending_levels):
            certificate.update(status="skipped_cannot_cross", evidence_upper_bound_free=upper,
                               next_threshold=min(self._pending_levels))
            return True
        return False

    def _certify(self, certificate):
        """Z_lower(h) for the fitted hypothesis h, eq. (10)."""
        from .certificates import certify_mode, combine_evidence
        from .verified import ball, upper_float, ctx
        h = self.fit.label
        mixture = certify_mode(self.arb_scatter, self.model.exact_definition['boxes'][h], self.model.prior,
                               task="mixture", candidate=self.fit.theta, gap_target=self.certificate_gap / 2,
                               max_cells=self.max_cells)
        expected_region = tuple((Fraction(lo), Fraction(hi)) for lo, hi in self.model.exact_definition['boxes'][h])
        if (not mixture.rigorous or not mixture.full_region_covered or mixture.region != expected_region
                or math.isnan(mixture.log_mixture_lower) or math.isnan(mixture.log_mixture_upper)
                or mixture.log_mixture_lower > mixture.log_mixture_upper):
            raise ArithmeticError('invalid mixture bounds')
        rivals = [m["J_global_lower"] for m in self.fit.per_mode if m["label"] != h]
        evidence, threshold, crosses = combine_evidence(mixture.log_mixture_lower, rivals,
                                                        delta=self.delta, log_inv_delta=self.log_inv_delta)
        with ctx.workprec(128):
            evidence_upper = upper_float(ball(mixture.log_mixture_upper) + min(
                ball(m['J_feasible_upper']) for m in self.fit.per_mode if m['label'] != h))
            evidence_gap = upper_float(ball(evidence_upper) - ball(evidence))
        certificate.update(status="gap_verified" if evidence_gap <= self.certificate_gap else "valid_loose",
                           rigorous=mixture.rigorous, evidence_lower=evidence, evidence_upper=evidence_upper,
                           evidence_gap=evidence_gap, threshold_upper=threshold,
                           log_mixture_lower=mixture.log_mixture_lower, log_mixture_upper=mixture.log_mixture_upper,
                           rival_profile_lowers=rivals, cells_used=mixture.cells_used, tested_label=h)
        if mixture.rigorous and math.isfinite(evidence) and crosses and self.first_stop_B is None:
            self.first_stop_B, self.first_label = self.B, h

    def observe(self, block):
        """Add the block, refit, certify, and return the record of this block."""
        self.stats.add_block(block)
        self.tracking.observe(block.action)
        numeric_error = None
        started = time.perf_counter()
        try:
            self.fit, self.arb_scatter = fit_all_modes(
                self.stats, max_cells=self.max_cells, gap_target=self.fit_gap, previous=self.fit,
                scatter=self.arb_scatter, precision_bits=self.precision_bits)
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            numeric_error = f"{type(exc).__name__}: {exc}"
            self.arb_scatter = None
            self.fit = unavailable_fit(self.stats, "numeric_unresolved")
        fit_seconds = time.perf_counter() - started
        self.timers["fit"] += fit_seconds
        certificate = {"status": "fit_unavailable", "rigorous": False, "evidence_lower": -math.inf,
                       "snapshot_id": self.stats.snapshot_id, "cells_used": 0}
        started = time.perf_counter()
        if self.fit.available and not self._skip_certificate(certificate):
            try:
                self._certify(certificate)
            except ArithmeticError as exc:
                numeric_error = f"{type(exc).__name__}: {exc}"
                certificate["status"] = "numeric_unresolved"
        certificate_seconds = time.perf_counter() - started
        self.timers["certificate"] += certificate_seconds
        evidence = certificate.get("evidence_lower")
        if self._pending_levels and isinstance(evidence, float) and math.isfinite(evidence):
            self._pending_levels = [t for t in self._pending_levels if not evidence > t]
        row = {"B": self.B, "n": self.stats.n, "action": block.action,
               "counts": self.tracking.N.copy(), "cumulative_target": self.tracking.W_tar.copy(),
               "fit": self.fit.to_dict(), "certificate": certificate,
               "fit_seconds": fit_seconds, "certificate_seconds": certificate_seconds,
               "numeric_error": numeric_error, **self._plan}
        self.rows.append(copy.deepcopy(row))
        self._plan = None
        return row


class FixedTargetPolicy(Policy):
    """Tracks a fixed allocation after the uniform warm-up (D-optimal design and the oracle targets).

    With project=True the target goes through the same forced exploration as Algorithm 1.
    """

    def __init__(self, model, allocation, project=True, **kwargs):
        super().__init__(model, "P3", **kwargs)
        allocation = np.asarray(allocation, float)
        if allocation.shape != (model.num_actions,) or np.any(allocation < 0) or not np.isclose(allocation.sum(), 1):
            raise ValueError("invalid fixed allocation")
        self.allocation = allocation.copy()
        self.project = project

    def _target(self):
        if self.B < self.model.initialization_blocks:
            return super()._target()
        return self.allocation.copy(), {'planning_source': 'fixed_target', 'allocation_source': 'fixed'}, self.project
