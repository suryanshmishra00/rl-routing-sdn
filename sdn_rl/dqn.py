"""Deep Q-Network agent -- Sec. III-D and Algorithm 1.

Pure-NumPy implementation (MLP + manual back-prop + Adam) so that the very
same code trains the policy and runs inside the Ryu controller without needing
a deep-learning framework on the controller VM.

Algorithm 1 components implemented here
  * Q-network  Q(s,a;theta) and target network Q'(s,a;theta')
  * replay buffer D, uniform random mini-batches
  * epsilon-greedy action selection (restricted to *valid* next hops)
  * target   y_t = r_t + gamma * max_a' Q'(s_{t+1}, a'; theta')   (0 bootstrap at flow end)
  * loss     L(theta) = E[(y_t - Q(s_t,a_t;theta))^2]
  * hard target update  theta' <- theta  every C steps
"""
from __future__ import annotations

import json
import numpy as np

from .config import DQNConfig


class MLP:
    """Fully-connected ReLU network with Adam optimiser."""

    def __init__(self, sizes, rng: np.random.Generator | None = None):
        self.sizes = list(sizes)
        rng = rng or np.random.default_rng(0)
        self.W = [rng.normal(0, np.sqrt(2.0 / i), (i, o)).astype(np.float32)
                  for i, o in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(o, dtype=np.float32) for o in sizes[1:]]
        self._m = [np.zeros_like(p) for p in self.W + self.b]
        self._v = [np.zeros_like(p) for p in self.W + self.b]
        self._t = 0

    # -- inference -------------------------------------------------------
    def forward(self, x, keep=False):
        acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0.0)
            acts.append(x)
        return (x, acts) if keep else x

    # -- training --------------------------------------------------------
    def backward(self, acts, dout):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        d = dout
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ d
            gb[i] = d.sum(0)
            if i > 0:
                d = (d @ self.W[i].T) * (acts[i] > 0)
        return gW + gb

    def adam_step(self, grads, lr, clip=None, b1=0.9, b2=0.999, eps=1e-8):
        if clip:
            norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads))
            if norm > clip:
                grads = [g * (clip / norm) for g in grads]
        self._t += 1
        params = self.W + self.b
        for i, (p, g) in enumerate(zip(params, grads)):
            self._m[i] = b1 * self._m[i] + (1 - b1) * g
            self._v[i] = b2 * self._v[i] + (1 - b2) * g * g
            mh = self._m[i] / (1 - b1 ** self._t)
            vh = self._v[i] / (1 - b2 ** self._t)
            p -= lr * mh / (np.sqrt(vh) + eps)

    def copy_from(self, other: "MLP"):
        for a, b in zip(self.W + self.b, other.W + other.b):
            a[...] = b


class ReplayBuffer:
    """Replay buffer D of transitions (s, a, r, s', done, valid-mask(s'))."""

    def __init__(self, capacity, state_dim, n_actions):
        self.cap, self.i, self.size = capacity, 0, 0
        self.s = np.zeros((capacity, state_dim), np.float32)
        self.s2 = np.zeros((capacity, state_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.d = np.zeros(capacity, np.float32)
        self.m2 = np.zeros((capacity, n_actions), bool)

    def add(self, s, a, r, s2, done, mask2):
        j = self.i
        self.s[j], self.a[j], self.r[j], self.s2[j], self.d[j], self.m2[j] = s, a, r, s2, float(done), mask2
        self.i = (self.i + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, n, rng):
        idx = rng.integers(0, self.size, n)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.d[idx], self.m2[idx]

    def __len__(self):
        return self.size


class DQNAgent:
    def __init__(self, state_dim: int, n_actions: int, cfg: DQNConfig | None = None, seed: int = 0):
        self.cfg = cfg or DQNConfig()
        self.state_dim, self.n_actions = state_dim, n_actions
        self.rng = np.random.default_rng(seed)
        sizes = [state_dim, *self.cfg.hidden, n_actions]
        self.q = MLP(sizes, self.rng)
        self.q_target = MLP(sizes, self.rng)
        self.q_target.copy_from(self.q)
        self.buffer = ReplayBuffer(self.cfg.buffer_size, state_dim, n_actions)
        self.steps = 0
        self.last_loss = float("nan")

    # ---------------------------------------------------------- acting
    def q_values(self, state):
        return self.q.forward(np.asarray(state, np.float32)[None])[0]

    def act(self, state, mask, epsilon: float) -> int:
        valid = np.flatnonzero(mask)
        if self.rng.random() < epsilon:
            return int(self.rng.choice(valid))
        qv = self.q_values(state)
        return int(valid[np.argmax(qv[valid])])

    # --------------------------------------------------------- learning
    def remember(self, s, a, r, s2, done, mask2):
        self.buffer.add(s, a, r, s2, done, mask2)
        self.steps += 1

    def train_step(self):
        c = self.cfg
        if len(self.buffer) < max(c.warmup_steps, c.batch_size):
            return None
        if self.steps % c.train_every == 0:
            s, a, r, s2, d, m2 = self.buffer.sample(c.batch_size, self.rng)
            q_next = self.q_target.forward(s2)
            q_next = np.where(m2, q_next, -np.inf).max(1)
            q_next = np.where(np.isfinite(q_next), q_next, 0.0)
            y = r + c.gamma * q_next * (1.0 - d)                 # target y_t
            q, acts = self.q.forward(s, keep=True)
            idx = np.arange(len(a))
            err = q[idx, a] - y
            self.last_loss = float((err ** 2).mean())            # L = E[(y - Q)^2]
            dq = np.zeros_like(q)
            dq[idx, a] = 2.0 * err / len(a)
            self.q.adam_step(self.q.backward(acts, dq), c.lr, c.grad_clip)
        if self.steps % c.target_update_every == 0:              # theta' <- theta
            self.q_target.copy_from(self.q)
        return self.last_loss

    # --------------------------------------------------------- persistence
    def save(self, path: str, extra: dict | None = None):
        meta = {"state_dim": self.state_dim, "n_actions": self.n_actions,
                "hidden": list(self.cfg.hidden), **(extra or {})}
        arrays = {f"W{i}": w for i, w in enumerate(self.q.W)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.q.b)})
        np.savez(path, meta=json.dumps(meta), **arrays)

    @staticmethod
    def load(path: str) -> "DQNAgent":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        agent = DQNAgent(meta["state_dim"], meta["n_actions"],
                         DQNConfig(hidden=tuple(meta["hidden"]), buffer_size=1))
        agent.meta = meta
        for i in range(len(agent.q.W)):
            agent.q.W[i][...] = z[f"W{i}"]
            agent.q.b[i][...] = z[f"b{i}"]
        agent.q_target.copy_from(agent.q)
        return agent
