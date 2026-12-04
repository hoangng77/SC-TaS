"""Nonlinear plants that are affine in the unknown parameter.

Each plant defines x' = base(x, u, a) + Phi(x, u, a) theta with features computed by `_bf`.
With exact=True the same expressions are evaluated in Arb, so the certificates get rigorous
enclosures of base and Phi from the stored observations.

States are carried in scaled units x~ = diag(scale) x chosen so that the process noise is
the identity; this is a change of units and leaves D(w) and the stopping time unchanged.

    Pendulum          Gymnasium Pendulum-v1 (no velocity clip), theta = (3g/2l, 3/ml^2)
    CartPole          Gymnasium CartPole-v1, free swing, theta = actuator gain
    TwoLinkArm        per-joint actuator faults, theta = (a1, a2)
    ArmSharedGain     one gain shared by both actuators, theta = eta
    Spacecraft_r1/2/3 reaction wheels sharing one gain, tests about 1, 2 or 3 axes
    Spacecraft_lib6   six-test library: each axis at a nominal and a low torque
"""
from fractions import Fraction
import math

import numpy as np

from .models import default_prior
from .verified import ball


class FeatureModel:
    """Base class: hard reset to x0, H steps of an open-loop (or known-feedback) test input."""
    static_features = None

    def __init__(self, name, d, m, p, H, x0, boxes, commands, dt, scale=None):
        self.name = name
        self.state_dim, self.input_dim, self.param_dim, self.H = d, m, p, H
        self.scale = np.ones(d) if scale is None else np.asarray(scale, float)
        self.x0 = np.asarray(x0, float) * self.scale
        self.dt = dt
        self.boxes = np.asarray(boxes, float)
        self.commands = [np.asarray(c, float) for c in commands]
        self.prior = default_prior()
        self.exact_definition = {
            "boxes": [[(Fraction(lo).limit_denominator(10**12), Fraction(hi).limit_denominator(10**12))
                       for lo, hi in box] for box in self.boxes],
            "A_terms": None, "B_terms": None, "static_features": None, "A_base": None, "B_fixed": None,
            "features": name, "dt": Fraction(dt).limit_denominator(10**12),
        }
        self.planning_moments = None

    @property
    def num_actions(self): return len(self.commands)

    @property
    def num_modes(self): return len(self.boxes)

    @property
    def initialization_blocks(self): return self.num_actions + self.state_dim + 2

    def control(self, action, t, x):
        return self.commands[int(action)][int(t)].copy()

    def base_and_features(self, x, u, action):
        xp = np.asarray(x, float) / self.scale
        base, phi = self._bf(xp, np.asarray(u, float), int(action), exact=False)
        return self.scale * base, self.scale[:, None] * phi

    def exact_base_and_features(self, x, u, action):
        xp = np.asarray(x, float) / self.scale
        base, phi = self._bf(xp, np.asarray(u, float), int(action), exact=True)
        sc = [ball(Fraction(float(v))) for v in self.scale]
        base = np.array([sc[i] * base[i] for i in range(len(base))], dtype=object)
        phi = np.array([[sc[i] * phi[i, j] for j in range(phi.shape[1])]
                        for i in range(phi.shape[0])], dtype=object)
        return base, phi

    def mean(self, theta, x, u, action):
        base, phi = self.base_and_features(x, u, action)
        return base + phi @ np.asarray(theta, float)

    def feature_moments(self, theta, sigma=1.0, n=120, seed=3):
        """Monte Carlo T[a, i, k, j, l] = E[(1/H) sum_s Phi_s[i, k] Phi_s[j, l]] along trajectories at theta."""
        rng = np.random.default_rng(seed)
        d, p, K = self.state_dim, self.param_dim, self.num_actions
        T = np.zeros((K, d, p, d, p))
        for a in range(K):
            for _ in range(n):
                x = self.x0.copy()
                for t in range(self.H):
                    u = self.control(a, t, x)
                    _, phi = self.base_and_features(x, u, a)
                    T[a] += np.einsum("ik,jl->ikjl", phi, phi) / self.H
                    x = self.mean(theta, x, u, a) + sigma * rng.standard_normal(d)
            T[a] /= n
        return T

    def attach_planning_moments(self, sigma=1.0, n=120, seed=3):
        """Planner moments at every box centre. The planner later uses the centre nearest its own
        estimate, so the true parameter never enters the allocation (Appendix E)."""
        centers = [np.asarray(b, float).mean(axis=1) for b in self.boxes]
        widths = [np.maximum(np.asarray(b, float)[:, 1] - np.asarray(b, float)[:, 0], 1e-12)
                  for b in self.boxes]
        tensors = [self.feature_moments(c, sigma, n, seed + h) for h, c in enumerate(centers)]
        self.planning_moments = (centers, widths, tensors)
        return self

    def planning_tensor(self, theta):
        centers, widths, tensors = self.planning_moments
        h = int(np.argmin([np.max(np.abs((theta - c) / w)) for c, w in zip(centers, widths)]))
        return tensors[h]


def _num(v, exact):
    return ball(Fraction(float(v))) if exact else float(v)


def _cos(v, exact):
    return ball(Fraction(float(v))).cos() if exact else math.cos(float(v))


def _sin(v, exact):
    return ball(Fraction(float(v))).sin() if exact else math.sin(float(v))


def _arr(rows, exact):
    return np.array(rows, dtype=object) if exact else np.array(rows, float)


class Pendulum(FeatureModel):
    """thetadot' = thetadot + dt (a sin(th) + b u),  th' = th + dt thetadot'  (semi-implicit Euler)."""

    def __init__(self):
        H, dt = 20, 0.05
        torques = [-2.0, -1.0, 0.0, 1.0, 2.0]
        super().__init__("Pendulum", d=2, m=1, p=2, H=H, x0=[0.3, 0.0],
                         boxes=[[(14.0, 16.0), (2.8, 3.2)],
                                [(14.0, 16.0), (1.9, 2.3)],
                                [(10.5, 12.5), (2.8, 3.2)]],
                         commands=[np.full((H, 1), t) for t in torques], dt=dt,
                         scale=np.full(2, 1.0 / 8.0e-2))

    def _bf(self, x, u, a, exact):
        dt = _num(self.dt, exact)
        th, thd = _num(x[0], exact), _num(x[1], exact)
        s, uu = _sin(x[0], exact), _num(u[0], exact)
        base = _arr([th + dt * thd, thd], exact)
        phi = _arr([[dt * dt * s, dt * dt * uu], [dt * s, dt * uu]], exact)
        return base, phi


class CartPole(FeatureModel):
    """Gymnasium CartPole-v1 equations (explicit Euler); the applied force is alpha F u.

    alpha enters only through the force term, so both accelerations are affine in it.
    """
    G, MC, MP, L, F = 9.8, 1.0, 0.1, 0.5, 10.0

    def __init__(self, sigma=0.07108):
        H, dt = 30, 0.02
        probes = [np.array([[1.0 if (t // k) % 2 else -1.0] for t in range(H)]) for k in (1, 2, 5, 15)]
        super().__init__("CartPole", d=4, m=1, p=1, H=H, x0=[0.0, 0.0, 0.05, 0.0],
                         boxes=[[(0.95, 1.05)], [(0.70, 0.82)], [(0.45, 0.57)]],
                         commands=probes, dt=dt, scale=np.full(4, 1.0 / sigma))

    def _bf(self, x, u, a, exact):
        n = lambda v: _num(v, exact)
        dt = n(self.dt)
        pos, vel, th, thd = (n(x[i]) for i in range(4))
        c, s = _cos(x[2], exact), _sin(x[2], exact)
        M, PML = self.MC + self.MP, self.MP * self.L
        D = n(self.L) * (n(4.0 / 3.0) - n(self.MP) * c * c / n(M))
        t0 = n(PML) * thd * thd * s / n(M)
        t1 = n(self.F) * n(u[0]) / n(M)
        th0 = (n(self.G) * s - c * t0) / D
        th1 = (n(0.0) - c * t1) / D
        x0 = t0 - n(PML) * th0 * c / n(M)
        x1 = t1 - n(PML) * th1 * c / n(M)
        base = _arr([pos + dt * vel, vel + dt * x0, th + dt * thd, thd + dt * th0], exact)
        phi = _arr([[n(0.0)], [dt * x1], [n(0.0)], [dt * th1]], exact)
        return base, phi


class TwoLinkArm(FeatureModel):
    """q'' = M0(q)^-1 [diag(a) tau_max u - C0(q, q') q' - G(q) - D0 q'],  theta = (a1, a2).

    The actuator gains enter only through the input term; gravity, Coriolis and damping are known.
    """
    m1, m2, l1, l2 = 3.0, 1.0, 0.20, 0.40
    tau_max = np.array([14.0, 5.0])
    damping = np.array([0.8, 0.30])
    g = 9.81
    KP, KD = np.array([20.0, 8.0]), np.array([3.0, 1.2])

    def __init__(self):
        H, dt = 30, 0.01
        t = np.arange(H) * dt
        probes = [
            np.stack([0.25 * np.sin(2 * np.pi * 5 * t), np.zeros(H)], 1),     # joint-1 dither
            np.stack([np.zeros(H), 0.35 * np.sin(2 * np.pi * 5 * t)], 1),     # joint-2 dither
            np.stack([0.18 * np.ones(H), 0.25 * np.ones(H)], 1),              # both joints, step
            np.stack([0.22 * np.sin(2 * np.pi * 4 * t),
                      -0.30 * np.sin(2 * np.pi * 4 * t)], 1),                 # anti-phase dither
        ]
        super().__init__("TwoLinkArm", d=4, m=2, p=2, H=H, x0=[0.2, -0.3, 0.0, 0.0],
                         boxes=[[(0.95, 1.05), (0.95, 1.05)],
                                [(0.55, 0.70), (0.95, 1.05)],
                                [(0.95, 1.05), (0.55, 0.70)]],
                         commands=probes, dt=dt, scale=np.full(4, 1.0 / 8.020e-2))

    def control(self, action, t, x):
        """Known gravity and damping compensation, a PD hold at x0, plus the test dither."""
        q1, q2, v1, v2 = (float(v) for v in np.asarray(x, float) / self.scale)
        grav = np.array([(self.m1 + self.m2) * self.g * self.l1 * math.sin(q1)
                         + self.m2 * self.g * self.l2 * math.sin(q1 + q2),
                         self.m2 * self.g * self.l2 * math.sin(q1 + q2)])
        damp = self.damping * np.array([v1, v2])
        hold = self.KP * (self.x0[:2] / self.scale[:2] - np.array([q1, q2])) - self.KD * np.array([v1, v2])
        u = (grav + damp + hold) / self.tau_max + self.commands[int(action)][int(t)]
        return np.clip(u, -1.0, 1.0)

    def _M0(self, q2, exact):
        c2 = _cos(q2, exact)
        a = self.m1 * self.l1**2 + self.m2 * (self.l1**2 + self.l2**2)
        b = self.m2 * self.l1 * self.l2
        cc = self.m2 * self.l2**2
        return _arr([[_num(a, exact) + _num(2 * b, exact) * c2, _num(cc, exact) + _num(b, exact) * c2],
                     [_num(cc, exact) + _num(b, exact) * c2, _num(cc, exact)]], exact)

    @staticmethod
    def _inv2(M, exact):
        det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
        return _arr([[M[1, 1] / det, -M[0, 1] / det], [-M[1, 0] / det, M[0, 0] / det]], exact)

    def _bf(self, x, u, a, exact):
        dt = _num(self.dt, exact)
        q1, q2, v1, v2 = (_num(x[i], exact) for i in range(4))
        Minv = self._inv2(self._M0(x[1], exact), exact)
        b = self.m2 * self.l1 * self.l2
        s2 = _sin(x[1], exact)
        # -C(q, q') q' for point masses at the link ends
        cor = _arr([_num(b, exact) * s2 * (_num(2.0, exact) * v1 * v2 + v2 * v2),
                    _num(0.0, exact) - _num(b, exact) * s2 * v1 * v1], exact)
        grav = _arr([_num((self.m1 + self.m2) * self.g * self.l1, exact) * _sin(x[0], exact)
                     + _num(self.m2 * self.g * self.l2, exact) * _sin(x[0] + x[1], exact),
                     _num(self.m2 * self.g * self.l2, exact) * _sin(x[0] + x[1], exact)], exact)
        damp = _arr([_num(self.damping[0], exact) * v1, _num(self.damping[1], exact) * v2], exact)
        acc_base = Minv @ (cor - grav - damp)
        cols = []
        for j in range(2):
            e = _arr([_num(self.tau_max[j] * float(u[j]), exact) if k == j else _num(0.0, exact)
                      for k in range(2)], exact)
            cols.append(Minv @ e)
        # semi-implicit Euler: v' = v + dt (a_known + a_theta), q' = q + dt v'
        base = _arr([q1 + dt * v1 + dt * dt * acc_base[0], q2 + dt * v2 + dt * dt * acc_base[1],
                     v1 + dt * acc_base[0], v2 + dt * acc_base[1]], exact)
        phi = _arr([[dt * dt * cols[0][0], dt * dt * cols[1][0]],
                    [dt * dt * cols[0][1], dt * dt * cols[1][1]],
                    [dt * cols[0][0], dt * cols[1][0]],
                    [dt * cols[0][1], dt * cols[1][1]]], exact)
        return base, phi


class TwoLinkArmSharedGain(TwoLinkArm):
    """The same arm with one gain eta shared by both actuators, theta = (eta,).

    Each test is a computed torque tau = M0(q) a_des asking for +A then -A rad/s^2 on one joint,
    from rest, with nothing else applied, so each test moves the residual along its own joint.
    Noise acts on the velocities; the positions get dt * sigma.
    """
    A_DES = (15.0, 13.0)
    SIGMA_V = 0.0251

    def __init__(self, H=4, dt=0.02, sigma=None):
        sigma = self.SIGMA_V if sigma is None else sigma
        h = H // 2
        bang = np.r_[np.ones(h), -np.ones(H - h)]
        probes = [np.stack([self.A_DES[0] * bang, 0 * bang], 1),
                  np.stack([0 * bang, self.A_DES[1] * bang], 1)]
        sq = dt * sigma
        FeatureModel.__init__(self, "ArmSharedGain", d=4, m=2, p=1, H=H, x0=[0.0, 0.0, 0.0, 0.0],
                              boxes=[[(0.95, 1.05)], [(0.75, 0.85)], [(0.55, 0.65)]],
                              commands=probes, dt=dt,
                              scale=np.array([1 / sq, 1 / sq, 1 / sigma, 1 / sigma]))

    def control(self, action, t, x):
        q2 = float(np.asarray(x, float)[1] / self.scale[1])
        M0 = np.asarray(self._M0(q2, False), float)
        return np.clip(M0 @ self.commands[int(action)][int(t)] / self.tau_max, -1.0, 1.0)

    def _bf(self, x, u, a, exact):
        base, phi = TwoLinkArm._bf(self, x, u, a, exact)
        col = (np.array([[phi[i, 0] + phi[i, 1]] for i in range(phi.shape[0])], dtype=object)
               if exact else phi.sum(axis=1, keepdims=True))
        return base, col


class SpacecraftSharedGain(FeatureModel):
    """Rigid spacecraft, three reaction wheels sharing one bus gain eta, theta = (eta,).

        J w' = eta tau - w x (J w),   d/dt (phi, theta, psi) = W(phi, theta) w   (ZYX Euler angles)

    Each test is a computed torque tau = J a_des asking for +A then -A rad/s^2 about one body
    axis (H = 2, dt = 0.1 s). Disturbance torques act on the rates; the angles get dt * sigma.
    """
    J = np.array([[12.0, 0.6, 0.4], [0.6, 10.0, 0.3], [0.4, 0.3, 8.0]])
    AXES, AMPS = (0, 1, 2), (0.050, 0.047, 0.044)

    def __init__(self, sigma=4.8e-4, H=2, dt=0.1, axes=None, amps=None, name=None):
        axes = self.AXES if axes is None else axes
        amps = self.AMPS if amps is None else amps
        self.Jinv = np.linalg.inv(self.J)
        h = H // 2
        bang = np.r_[np.ones(h), -np.ones(H - h)]
        probes = []
        for ax, amp in zip(axes, amps):
            a_des = np.zeros((H, 3))
            a_des[:, ax] = amp * bang
            probes.append(a_des)
        sq = dt * sigma
        FeatureModel.__init__(self, name or type(self).__name__, d=6, m=3, p=1, H=H, x0=np.zeros(6),
                              boxes=[[(0.95, 1.05)], [(0.75, 0.85)], [(0.55, 0.65)]], commands=probes,
                              dt=dt, scale=np.array([1 / sq] * 3 + [1 / sigma] * 3))

    def control(self, action, t, x):
        return self.J @ self.commands[int(action)][int(t)]

    def _bf(self, x, u, a, exact):
        dt = _num(self.dt, exact)
        ang = [_num(x[i], exact) for i in range(3)]
        w = [_num(x[3 + i], exact) for i in range(3)]
        zero = _num(0.0, exact)
        J = [[_num(self.J[i, j], exact) for j in range(3)] for i in range(3)]
        Ji = [[_num(self.Jinv[i, j], exact) for j in range(3)] for i in range(3)]
        Jw = [sum((J[i][j] * w[j] for j in range(3)), zero) for i in range(3)]
        cross = [w[1] * Jw[2] - w[2] * Jw[1], w[2] * Jw[0] - w[0] * Jw[2], w[0] * Jw[1] - w[1] * Jw[0]]
        acc0 = [zero - sum((Ji[i][j] * cross[j] for j in range(3)), zero) for i in range(3)]
        tau = [_num(float(u[i]), exact) for i in range(3)]
        acc1 = [sum((Ji[i][j] * tau[j] for j in range(3)), zero) for i in range(3)]
        sp, cp, st, ct = _sin(x[0], exact), _cos(x[0], exact), _sin(x[1], exact), _cos(x[1], exact)
        tt = st / ct
        W = [[_num(1.0, exact), sp * tt, cp * tt], [zero, cp, zero - sp], [zero, sp / ct, cp / ct]]
        wb = [w[i] + dt * acc0[i] for i in range(3)]
        Wwb = [sum((W[i][j] * wb[j] for j in range(3)), zero) for i in range(3)]
        Wa1 = [sum((W[i][j] * acc1[j] for j in range(3)), zero) for i in range(3)]
        base = _arr([ang[i] + dt * Wwb[i] for i in range(3)] + wb, exact)
        phi = _arr([[dt * dt * Wa1[i]] for i in range(3)] + [[dt * acc1[i]] for i in range(3)], exact)
        return base, phi


class Spacecraft_r1(SpacecraftSharedGain):
    """Three tests about x at different amplitudes: rank-one mismatch."""
    AXES = (0, 0, 0)


class Spacecraft_r2(SpacecraftSharedGain):
    AXES, AMPS = (0, 1), (0.050, 0.047)


class Spacecraft_r3(SpacecraftSharedGain):
    AXES = (0, 1, 2)


class Spacecraft_lib6(SpacecraftSharedGain):
    """Each axis at a nominal torque (energies 4 : 3 : 2 across x, y, z) and at 0.4x that torque."""
    AXES = (0, 1, 2, 0, 1, 2)
    AMPS = (0.050, 0.0433, 0.0354, 0.020, 0.0173, 0.0141)


PLANTS = {"Pendulum": Pendulum, "CartPole": CartPole, "TwoLinkArm": TwoLinkArm,
          "ArmSharedGain": TwoLinkArmSharedGain, "Spacecraft_r1": Spacecraft_r1,
          "Spacecraft_r2": Spacecraft_r2, "Spacecraft_r3": Spacecraft_r3, "Spacecraft_lib6": Spacecraft_lib6}


def make_plant(name, planning_moments=True):
    plant = PLANTS[name]()
    return plant.attach_planning_moments() if planning_moments else plant
