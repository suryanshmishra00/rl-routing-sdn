import numpy as np

from sdn_rl.config import DQNConfig
from sdn_rl.dqn import DQNAgent, MLP


def test_backprop_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    net = MLP([6, 8, 5, 4], rng)
    for i in range(len(net.W)):                       # float64 for a clean check
        net.W[i] = net.W[i].astype(np.float64); net.b[i] = net.b[i].astype(np.float64)
    x = rng.normal(size=(7, 6))
    tgt = rng.normal(size=(7, 4))

    def loss():
        return float(((net.forward(x) - tgt) ** 2).sum() / 2)

    out, acts = net.forward(x, keep=True)
    grads = net.backward(acts, out - tgt)
    params = net.W + net.b
    for p, g in zip(params, grads):
        for _ in range(5):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            old = p[idx]; h = 1e-5
            p[idx] = old + h; lp = loss()
            p[idx] = old - h; lm = loss()
            p[idx] = old
            assert abs((lp - lm) / (2 * h) - g[idx]) < 1e-4 * max(1, abs(g[idx]))


def test_act_respects_mask():
    ag = DQNAgent(12, 6, DQNConfig(hidden=(16,)), seed=0)
    mask = np.array([0, 0, 1, 0, 1, 0], bool)
    s = np.random.default_rng(1).normal(size=12).astype(np.float32)
    for eps in (0.0, 1.0):
        assert all(ag.act(s, mask, eps) in (2, 4) for _ in range(50))


def test_learns_a_simple_masked_bandit():
    """Q-learning sanity: action 3 always pays +1, others -1 (done every step)."""
    cfg = DQNConfig(hidden=(16,), warmup_steps=64, batch_size=32, lr=5e-3, target_update_every=50)
    ag = DQNAgent(4, 5, cfg, seed=0)
    rng = np.random.default_rng(0)
    mask = np.ones(5, bool)
    for _ in range(1500):
        s = rng.normal(size=4).astype(np.float32)
        a = ag.act(s, mask, 0.5)
        ag.remember(s, a, 1.0 if a == 3 else -1.0, s, True, mask)
        ag.train_step()
    s = rng.normal(size=4).astype(np.float32)
    assert ag.act(s, mask, 0.0) == 3


def test_target_net_syncs_every_C_steps_and_save_load(tmp_path):
    cfg = DQNConfig(hidden=(8,), warmup_steps=8, batch_size=8, target_update_every=10)
    ag = DQNAgent(4, 3, cfg, seed=0)
    mask = np.ones(3, bool)
    rng = np.random.default_rng(0)
    for _ in range(9):
        s = rng.normal(size=4).astype(np.float32)
        ag.remember(s, 0, 1.0, s, False, mask); ag.train_step()
    assert not np.allclose(ag.q.W[0], ag.q_target.W[0])      # online moved, target frozen
    s = rng.normal(size=4).astype(np.float32)
    ag.remember(s, 0, 1.0, s, False, mask); ag.train_step()   # step 10 -> sync
    assert np.allclose(ag.q.W[0], ag.q_target.W[0])
    p = tmp_path / "m.npz"; ag.save(str(p))
    ag2 = DQNAgent.load(str(p))
    assert np.allclose(ag.q_values(s), ag2.q_values(s))
