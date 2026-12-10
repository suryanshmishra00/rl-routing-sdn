import numpy as np

from sdn_rl.baselines import DQNPolicy, ShortestPath
from sdn_rl.config import DQNConfig
from sdn_rl.controller_logic import PathPlanner
from sdn_rl.dqn import DQNAgent
from sdn_rl.env import RoutingEnv
from sdn_rl.topology import export_topology


def test_planner_matches_simulator_policy(tmp_path):
    """The code that runs inside Ryu must take the same routing decisions as the
    policy evaluated in the simulator, given the same telemetry."""
    env = RoutingEnv()
    topo, model = str(tmp_path / "topo.json"), str(tmp_path / "m.npz")
    export_topology(env.g, topo)
    agent = DQNAgent(env.observation_space.shape[0], env.n, DQNConfig(hidden=(32, 32)), seed=3)
    agent.save(model, extra={"use_security_features": True})
    planner = PathPlanner(topo, model, mode="rl")
    pol = DQNPolicy(agent)

    checked = 0
    for seed in range(5):
        obs, _ = env.reset(seed=seed, options={"scenario": "mixed"})
        for _ in range(env.n_flows):
            util = {e: float(env.util[i]) for i, e in enumerate(env.edges)}
            path, info = planner.plan(env.src, env.dst, env.ids_scores, util)
            done_flow = False
            while not done_flow:
                obs, r, term, trunc, inf = env.step(pol.select(env, obs))
                done_flow = inf["flow_done"]
                if term:
                    break
            if not info.get("fallback"):
                assert list(env.flow_log[-1]["path"]) == path
                checked += 1
            if term:
                break
    assert checked > 50


def test_static_shortest_path_matches_baseline(tmp_path):
    env = RoutingEnv()
    topo = str(tmp_path / "topo.json"); export_topology(env.g, topo)
    planner = PathPlanner(topo, mode="sp")
    sp = ShortestPath(env)
    for s in range(env.n):
        for d in range(env.n):
            if s == d:
                continue
            p = planner.plan(s, d, np.zeros(env.n), {})[0]
            assert p[0] == s and p[-1] == d and p[1] == sp.nh[(s, d)]
