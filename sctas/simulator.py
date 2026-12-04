"""The true instance and the block simulator; the policy never sees either."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class Truth:
    theta: np.ndarray
    Q: np.ndarray
    label: int
    instance_id: str = 'unspecified'

    def __post_init__(self):
        theta = np.asarray(self.theta, dtype=float).copy()
        q = np.asarray(self.Q, dtype=float).copy()
        if not np.allclose(q, q.T, rtol=0, atol=1e-14):
            raise ValueError('Q must be symmetric')
        np.linalg.cholesky(q)
        theta.setflags(write=False)
        q.setflags(write=False)
        object.__setattr__(self, 'theta', theta)
        object.__setattr__(self, 'Q', q)


def box_center_truth(model, mode=0):
    """Truth at the centre of box `mode` with Q* = I (theta* = 0 for the nominal S1 box)."""
    theta = np.asarray(model.boxes[int(mode)], float).mean(axis=1)
    if model.name == 'S1':
        if mode == 0:
            theta[:] = 0.
        return Truth(theta, np.eye(model.state_dim), int(mode), f'S1/H{mode}_center/c=1')
    return Truth(theta, np.eye(model.state_dim), int(mode), f'{model.name}/box{mode}')


@dataclass(frozen=True)
class Block:
    x: np.ndarray
    u: np.ndarray
    x_next: np.ndarray
    action: int
    block_id: int


class Simulator:
    """Hard reset, then H transitions under one controller.

    The noise of the k-th use of controller a depends only on (seed, run_id, a, k), so rules that
    share a run_id see the same noise whenever they use the same controller (paired comparisons).
    """

    def __init__(self, model, truth: Truth, seed=20260923, run_id=0):
        if truth.theta.shape != (model.param_dim,) or truth.Q.shape != (model.state_dim, model.state_dim):
            raise ValueError('truth dimensions disagree with the model')
        self.model = model
        self._truth = truth
        self._noise_factor = np.linalg.cholesky(truth.Q)
        digest = hashlib.sha256(json.dumps(run_id, sort_keys=True, separators=(',', ':'),
                                           ensure_ascii=True).encode('utf-8')).digest()
        self._stream_key = [int(seed)] + [int.from_bytes(digest[j:j + 4], 'little') for j in range(0, 32, 4)]
        self.action_calls = np.zeros(model.num_actions, dtype=np.int64)
        self.blocks = 0

    def sample_block(self, action):
        action = int(action)
        rng = np.random.default_rng(np.random.SeedSequence(
            self._stream_key + [action, int(self.action_calls[action])]))
        x = self.model.x0.copy()
        states, inputs, next_states = [], [], []
        for t in range(self.model.H):
            u = self.model.control(action, t, x)
            x_next = (self.model.mean(self._truth.theta, x, u, action)
                      + self._noise_factor @ rng.standard_normal(self.model.state_dim))
            states.append(x.copy())
            inputs.append(u.copy())
            next_states.append(x_next.copy())
            x = x_next
        self.action_calls[action] += 1
        self.blocks += 1
        return Block(np.asarray(states), np.asarray(inputs), np.asarray(next_states), action, self.blocks)
