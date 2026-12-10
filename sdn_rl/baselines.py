"""Baseline routing policies evaluated in the same environment.

All policies expose  select(env, obs) -> next-hop id  and see only information
that a real controller has, EXCEPT `OracleSecure`, which is an upper bound.
"""
import networkx as nx
import numpy as np


class ShortestPath:
    """Static shortest-path routing (the paper's baseline): Dijkstra on the
    static link delay.  Blind to attacks and to congestion."""
    name = "Shortest Path"

    def __init__(self, env):
        self.nh = {}
        for dst in env.g.nodes:
            paths = nx.single_source_dijkstra_path(env.g, dst, weight="delay")
            for src, p in paths.items():
                if src != dst:
                    self.nh[(src, dst)] = p[-2]          # path is dst->...->src reversed

    def select(self, env, obs):
        a = self.nh[(env.cur, env.dst)]
        return a if env.action_mask()[a] else int(np.flatnonzero(env.action_mask())[0])


class IDSAwareShortestPath:
    """Reactive 'IDS + routing' pipeline discussed in Sec. II: shortest path that
    avoids switches the anomaly detector flags (score > threshold).  Uses exactly
    the same noisy telemetry as the RL agent (so it suffers false +/-)."""
    name = "IDS-aware Shortest Path"

    def __init__(self, env=None, threshold=0.5, penalty=1e3):
        self.th, self.pen = threshold, penalty

    def select(self, env, obs):
        flagged = env.ids_scores > self.th

        def w(u, v, d):
            return d["delay"] + (self.pen if flagged[v] and v != env.dst else 0.0)
        g = env.g.subgraph([i for i in range(env.n) if env.visited[i] == 0 or i == env.cur])
        try:
            p = nx.dijkstra_path(g, env.cur, env.dst, weight=w)
            return p[1]
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return int(np.flatnonzero(env.action_mask())[0]) if env.action_mask().any() else 0


class OracleSecure:
    """Upper bound: shortest path on the benign sub-network using ground truth
    (knows the compromised set and the current link delays)."""
    name = "Oracle (ground truth)"

    def select(self, env, obs):
        bad = env.threat.compromised
        g = env.g.subgraph([i for i in range(env.n) if i not in bad and (env.visited[i] == 0 or i == env.cur)])

        def w(u, v, d):
            return env.link_delay[env.nbr_edge[u, v]] + env.node_delay[v]
        try:
            return nx.dijkstra_path(g, env.cur, env.dst, weight=w)[1]
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return int(np.flatnonzero(env.action_mask())[0]) if env.action_mask().any() else 0


class DQNPolicy:
    name = "RL (DQN)"

    def __init__(self, agent, name=None, hide_security=None):
        self.agent = agent
        if name:
            self.name = name
        if hide_security is None:      # ablation models were trained with the IDS block zeroed
            hide_security = not getattr(agent, "meta", {}).get("use_security_features", True)
        self.hide = hide_security

    def select(self, env, obs):
        if self.hide:
            obs = obs.copy()
            obs[4 * env.n:5 * env.n] = 0.0
        return self.agent.act(obs, env.action_mask(), epsilon=0.0)
