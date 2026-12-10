"""Framework-free routing logic used by the Ryu application (Sec. III-E).

`PathPlanner` turns controller telemetry (per-switch anomaly scores and per-link
utilisation) into a route, either with the trained Q-network (mode="rl") or with
static shortest path (mode="sp", the baseline).  It depends only on NumPy, so it
is unit-tested against the simulator (tests/test_planner.py) and can be reused
outside Ryu.
"""
from __future__ import annotations

import heapq
import json

import numpy as np

from .dqn import DQNAgent
from .features import build_state


class PathPlanner:
    def __init__(self, topology_json: str, model_path: str | None = None, mode: str = "rl", max_hops: int = 12):
        with open(topology_json) as f:
            topo = json.load(f)
        self.n = len(topo["nodes"])
        self.mode, self.max_hops = mode, max_hops
        self.adj = np.zeros((self.n, self.n), dtype=np.float32)
        self.delay = np.full((self.n, self.n), np.inf)
        self.capacity = {}
        for l in topo["links"]:
            u, v = l["u"], l["v"]
            self.adj[u, v] = self.adj[v, u] = 1.0
            self.delay[u, v] = self.delay[v, u] = l["delay_ms"]
            self.capacity[(min(u, v), max(u, v))] = l["capacity_mbps"]
        self.hopdist = self._hop_distances()
        self.diameter = float(self.hopdist.max())
        self.agent = DQNAgent.load(model_path) if mode == "rl" else None
        self.use_security = True if self.agent is None else self.agent.meta.get("use_security_features", True)

    # ------------------------------------------------------------ helpers
    def _hop_distances(self):
        d = np.full((self.n, self.n), np.inf)
        for s in range(self.n):
            d[s, s] = 0
            q = [s]
            for x in q:
                for y in np.flatnonzero(self.adj[x]):
                    if np.isinf(d[s, y]):
                        d[s, y] = d[s, x] + 1
                        q.append(int(y))
        return d.astype(np.float32)

    def shortest_path(self, src: int, dst: int):
        """Static Dijkstra on link delay (baseline and fallback)."""
        dist = {src: 0.0}
        prev = {}
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == dst:
                break
            if d > dist.get(u, np.inf):
                continue
            for v in np.flatnonzero(self.adj[u]):
                nd = d + self.delay[u, v]
                if nd < dist.get(int(v), np.inf):
                    dist[int(v)], prev[int(v)] = nd, u
                    heapq.heappush(pq, (nd, int(v)))
        path = [dst]
        while path[-1] != src:
            path.append(prev[path[-1]])
        return path[::-1]

    # --------------------------------------------------------------- plan
    def plan(self, src: int, dst: int, ids_scores, link_util: dict):
        """Return (path, info).  `link_util` maps (min(u,v), max(u,v)) -> utilisation."""
        if self.mode == "sp":
            return self.shortest_path(src, dst), {"mode": "sp"}
        n = self.n
        ids_scores = np.asarray(ids_scores, dtype=np.float32)
        util = np.zeros((n, n), dtype=np.float32)
        for (u, v), x in link_util.items():
            util[u, v] = util[v, u] = x
        node_util = util.max(axis=1)
        visited = np.zeros(n, dtype=np.float32)
        visited[src] = 1.0
        cur, path = src, [src]
        for _ in range(self.max_hops):
            mask = (self.adj[cur] > 0) & (visited == 0)
            if not mask.any():
                break
            s = build_state(n, cur, dst, visited, ids_scores, util[cur], node_util,
                            self.hopdist[:, dst], self.diameter, use_security=self.use_security)
            a = self.agent.act(s, mask, epsilon=0.0)
            path.append(a)
            visited[a] = 1.0
            cur = a
            if cur == dst:
                return path, {"mode": "rl", "fallback": False}
        return self.shortest_path(src, dst), {"mode": "rl", "fallback": True, "failed_path": path}
