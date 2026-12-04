"""Floating-point stopping statistics evaluated on every prefix of a recorded run.

Sampling does not depend on delta, so one run gives the stopping time of a rule at every level.
All systems here have one parameter entering affinely: residual e = y - base - Phi theta.

Known-covariance certificate (natural method and the true-Q* check), for a fixed Q:
    Z(h) = log int l_B(theta, Q) Pi_h(dtheta) - log sup_{theta in Theta_-h} l_B(theta, Q)
with Pi_h uniform on the box. The natural method plugs in Q_hat_B = S_B(theta_hat_B) / n_B.

Our statistic without certification (`statistic`), with Q shared by all controllers ("shared") or one
covariance per controller ("separate"), and an IW(nu, q I) mixture:
    log m = -(n d/2) log pi + log G_d((nu+n)/2) - log G_d(nu/2) + (nu d/2) log q - ((nu+n)/2) log det(S + q I)
It lies inside the certified bounds recorded by the runs at every checked block.
"""
import math

import numpy as np
from scipy.special import log_ndtr, logsumexp, multigammaln


def transitions(model, raw):
    """(residual y - base, Phi, block index) for every transition of the run, in order."""
    X, U, Y, A = raw["x"], raw["u"], raw["x_next"], raw["action"]
    Bn, H, d = Y.shape
    r, P, blk = [], [], []
    for b in range(Bn):
        for s in range(H):
            if getattr(model, "static_features", None) is not None:
                base, phi = np.zeros(d), np.asarray(model.static_features[A[b]], float)
            else:
                base, phi = model.base_and_features(X[b, s], U[b, s], int(A[b]))
            r.append(Y[b, s] - base); P.append(np.asarray(phi, float).reshape(d, -1)); blk.append(b)
    return np.array(r), np.array(P)[:, :, 0], np.array(blk)          # p = 1


def _logdiffexp(a, b):          # log(e^a - e^b), a > b
    return a + np.log1p(-np.exp(b - a))


def global_fit_from_moments(Srr, Srp, Spp, n, boxes, grid=4001):
    """Profile ML fit: minimise log det S(theta), S(theta) = Srr - theta (Srp + Srp^T) + theta^2 Spp."""
    best = None
    C = Srp + Srp.T
    for h, (lo, hi) in enumerate(boxes):
        th = np.linspace(lo, hi, grid)
        S = Srr[None] - th[:, None, None] * C[None] + (th ** 2)[:, None, None] * Spp[None]
        ld = np.linalg.slogdet(S)[1]
        k = int(np.nanargmin(ld))
        if best is None or ld[k] < best[0]:
            best = (ld[k], h, th[k])
    _, h, t = best
    return h, t, (Srr - t * C + t * t * Spp) / n


def certificate_from_moments(Srr, Srp, Spp, n, Q, boxes):
    """Log-mixture and profile log-likelihood of every box for a fixed Q, from the sufficient statistics."""
    Qi = np.linalg.inv(Q)
    Aq = float(np.sum(Qi * Spp)); c1 = float(np.sum(Qi * Srp)); c0 = float(np.sum(Qi * Srr))
    mth = c1 / Aq
    K0 = -0.5 * (c0 - c1 * c1 / Aq) - 0.5 * n * np.linalg.slogdet(2 * np.pi * Q)[1]
    s = math.sqrt(Aq); logmix, prof = [], []
    for lo, hi in boxes:
        u, l = s * (hi - mth), s * (lo - mth)
        val = (_logdiffexp(log_ndtr(-l), log_ndtr(-u)) if l > 0 else _logdiffexp(log_ndtr(u), log_ndtr(l)))
        logmix.append(K0 + 0.5 * math.log(2 * math.pi / Aq) + val - math.log(hi - lo))
        tc = min(max(mth, lo), hi); prof.append(K0 - 0.5 * Aq * (tc - mth) ** 2)
    return logmix, prof


def first_stops(model, raw, boxes, Qstar, deltas, B_mins):
    """First stops {B_min: {"natural": {delta: (B, label)}, "knownQ": {...}}} of the plug-in and true-Q*
    certificates, for each earliest allowed block B_min (1, or the warm-up B_init)."""
    r, P, blk = transitions(model, raw)
    M = len(boxes); Bn = int(blk.max()) + 1
    out = {bm: {"natural": {}, "knownQ": {}} for bm in B_mins}
    d = r.shape[1]
    Srr = np.zeros((d, d)); Srp = np.zeros((d, d)); Spp = np.zeros((d, d)); n = 0
    for B in range(1, Bn + 1):
        k = blk == B - 1
        Srr += r[k].T @ r[k]; Srp += r[k].T @ P[k]; Spp += P[k].T @ P[k]; n += int(k.sum())
        if n <= d:
            continue
        h, t, Qhat = global_fit_from_moments(Srr, Srp, Spp, n, boxes)
        ok = np.linalg.eigvalsh(Qhat).min() > 1e-12 * np.trace(Qhat)
        for name, Q in (("natural", Qhat), ("knownQ", Qstar)):
            if name == "natural" and not ok:
                continue
            logmix, prof = certificate_from_moments(Srr, Srp, Spp, n, Q, boxes)
            lab = h if name == "natural" else int(np.argmax(prof))
            Z = logmix[lab] - max(prof[g] for g in range(M) if g != lab)
            for bm in B_mins:
                if B < bm:
                    continue
                for dl in deltas:
                    if dl not in out[bm][name] and Z > math.log(M - 1) - math.log(dl):
                        out[bm][name][dl] = (B, lab)
    return out


class Prefix:
    """Accumulates per-controller sufficient statistics block by block."""
    def __init__(self, K, d):
        self.K, self.d = K, d
        self.Srr = np.zeros((K, d, d)); self.Srp = np.zeros((K, d, d)); self.Spp = np.zeros((K, d, d))
        self.n = np.zeros(K, int)

    def add(self, a, r, P):
        self.Srr[a] += r.T @ r; self.Srp[a] += r.T @ P; self.Spp[a] += P.T @ P; self.n[a] += len(r)

    def S(self, th, a=None):
        """Scatter at grid th: shape (T, d, d); a=None pools all controllers."""
        if a is None:
            Srr, Srp, Spp = self.Srr.sum(0), self.Srp.sum(0), self.Spp.sum(0)
        else:
            Srr, Srp, Spp = self.Srr[a], self.Srp[a], self.Spp[a]
        C = Srp + Srp.T
        return Srr[None] - th[:, None, None] * C[None] + (th ** 2)[:, None, None] * Spp[None]


def log_iw_marginal(S, n, d, nu, scales, weights):
    """log int prod N(e;0,Q) IW-mixture(dQ), vectorised over the leading axis of S."""
    out = []
    for q, w in zip(scales, weights):
        const = (-n * d / 2 * math.log(math.pi) + multigammaln((nu + n) / 2, d) - multigammaln(nu / 2, d)
                 + nu * d / 2 * math.log(q))
        ld = np.linalg.slogdet(S + q * np.eye(d))[1]
        out.append(math.log(w) + const - (nu + n) / 2 * ld)
    return logsumexp(np.array(out), axis=0)


def log_profile(S, n, d):
    """max_Q log prod N(e;0,Q) = -(n d/2)(log 2 pi + 1) - (n/2) log det(S/n); -inf if S singular."""
    sgn, ld = np.linalg.slogdet(S)
    val = -n * d / 2 * (math.log(2 * math.pi) + 1) - n / 2 * (ld - d * math.log(n))
    return np.where(sgn > 0, val, np.inf)          # singular scatter: likelihood unbounded


def statistic(pre, boxes, label, mode, prior, grid=2001):
    """Z(label) for mode 'shared' or 'separate'."""
    d = pre.d; nu = prior.get("nu", d + 2); scales = prior.get("scales", [1.0])
    weights = prior.get("weights", [1.0 / len(scales)] * len(scales))
    groups = [None] if mode == "shared" else [a for a in range(pre.K) if pre.n[a] > 0]
    def per_theta(th, kind):
        tot = np.zeros(len(th))
        for a in groups:
            n = pre.n.sum() if a is None else pre.n[a]
            S = pre.S(th, a)
            tot = tot + (log_iw_marginal(S, n, d, nu, scales, weights) if kind == "mix" else log_profile(S, n, d))
        return tot
    lo, hi = boxes[label]; th = np.linspace(lo, hi, grid)
    lm = per_theta(th, "mix")
    log_mix = logsumexp(lm) + math.log((hi - lo) / (grid - 1)) - math.log(hi - lo)   # Riemann, uniform prior
    prof = -np.inf
    for g, (l2, h2) in enumerate(boxes):
        if g != label:
            prof = max(prof, np.max(per_theta(np.linspace(l2, h2, grid), "prof")))
    return log_mix - prof


def fit_label(pre, boxes, mode, grid=2001):
    """Label of the profile-likelihood fit under the given covariance class."""
    best = (np.inf, None)
    d = pre.d
    for g, (lo, hi) in enumerate(boxes):
        th = np.linspace(lo, hi, grid)
        if mode == "shared":
            J = -log_profile(pre.S(th), pre.n.sum(), d)
        else:
            J = -sum(log_profile(pre.S(th, a), pre.n[a], d) for a in range(pre.K) if pre.n[a] > 0)
        k = int(np.nanargmin(J))
        if J[k] < best[0]:
            best = (J[k], g)
    return best[1]
