import numpy as np
import networkx as nx
import pytest

from sdn_rl.baselines import OracleSecure, ShortestPath
from sdn_rl.config import EnvConfig
from sdn_rl.env import RoutingEnv
from sdn_rl.features import state_dim
from sdn_rl.threats import SCENARIOS, sample_threat


def rollout(env, policy, seed, scenario, **kw):
    obs, info = env.reset(seed=seed, options={"scenario": scenario, **kw})
    done, total = False, 0.0
    while not done:
        obs, r, term, trunc, info = env.step(policy.select(env, obs))
        total += r
        done = term or trunc
    return list(env.flow_log), total


def test_topology_is_scale_free_20_nodes():
    env = RoutingEnv()
    assert env.n == 20 and nx.is_connected(env.g)
    deg = sorted((d for _, d in env.g.degree), reverse=True)
    assert deg[0] >= 3 * np.median(deg) / 2          # hub-dominated degree distribution


def test_observation_and_action_spaces():
    env = RoutingEnv()
    obs, info = env.reset(seed=1, options={"scenario": "blackhole"})
    assert obs.shape == (state_dim(20),) and env.observation_space.contains(obs)
    assert info["action_mask"].sum() == len(list(env.g.neighbors(env.src)))
    assert obs[env.src] == 1 and obs[20 + env.dst] == 1


def test_illegal_action_rejected():
    env = RoutingEnv()
    env.reset(seed=1)
    bad = int(np.flatnonzero(~env.action_mask())[0])
    with pytest.raises(AssertionError):
        env.step(bad)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_episode_runs_and_terminates(scenario):
    env = RoutingEnv()
    log, _ = rollout(env, ShortestPath(env), 3, scenario)
    assert len(log) == env.cfg.flows_per_episode
    for f in log:
        assert 0.0 <= f["pdr"] <= 1.0 and f["path"][0] == f["src"]
        assert f["reached"] and f["path"][-1] == f["dst"]
        assert len(set(f["path"])) == len(f["path"])        # loop-free


def test_same_seed_is_deterministic():
    env = RoutingEnv()
    a, ra = rollout(env, ShortestPath(env), 11, "mixed")
    b, rb = rollout(env, ShortestPath(env), 11, "mixed")
    assert ra == rb and [f["path"] for f in a] == [f["path"] for f in b]


def test_paired_scenarios_identical_across_policies():
    """Different policies must face the same flows and the same threats."""
    env = RoutingEnv()
    a, _ = rollout(env, ShortestPath(env), 5, "dynamic")
    b, _ = rollout(env, OracleSecure(), 5, "dynamic")
    assert [(f["src"], f["dst"]) for f in a] == [(f["src"], f["dst"]) for f in b]


def test_threats_keep_benign_network_connected_and_endpoints_benign():
    env = RoutingEnv()
    rng = np.random.default_rng(0)
    for kind in SCENARIOS[1:]:
        for _ in range(30):
            t = sample_threat(kind, env.g, env.cfg, rng)
            good = [n for n in env.g if n not in t.compromised]
            assert nx.is_connected(env.g.subgraph(good))
    log, _ = rollout(env, ShortestPath(env), 9, "mixed")
    comp = env.threats[0].compromised
    assert all(f["src"] not in comp and f["dst"] not in comp for f in log)


def test_attacks_hurt_static_routing_and_oracle_recovers():
    env = RoutingEnv()
    sp, orc = [], []
    for s in range(20):
        sp += [f["pdr"] for f in rollout(env, ShortestPath(env), s, "blackhole")[0]]
        orc += [f["pdr"] for f in rollout(env, OracleSecure(), s, "blackhole")[0]]
    assert np.mean(sp) < 0.92 < 0.97 < np.mean(orc)


def test_normal_network_is_healthy():
    env = RoutingEnv()
    pdr = np.mean([f["pdr"] for s in range(10) for f in rollout(env, ShortestPath(env), s, "normal")[0]])
    assert pdr > 0.97


def test_security_features_can_be_ablated():
    env = RoutingEnv(EnvConfig(use_security_features=False))
    obs, _ = env.reset(seed=2, options={"scenario": "blackhole"})
    assert obs[4 * 20:5 * 20].sum() == 0
