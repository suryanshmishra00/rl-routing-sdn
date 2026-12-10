"""Gym environment for secure adaptive routing in SDN  (Sec. III-C of the paper).

MDP
---
* One *step* = one routing decision of the SDN controller: "from switch `cur`,
  which neighbour is the next hop towards `dst`?"  (action space = next-hop id)
* One *flow* = a sequence of steps from source to destination.  The flow ends
  when it reaches the destination, hits a dead end, or exceeds the TTL.
* One *episode* = `flows_per_episode` consecutive flows under one threat
  scenario (normal / blackhole / dos / mixed / dynamic), as in Algorithm 1
  ("for each flow f in episode").

The network is a lightweight analytic emulation of what Mininet + Ryu would
measure (link utilisation -> queueing delay & loss, blackhole drops, DoS
floods).  `deployment/` contains the Mininet topology and the Ryu application
that run the same trained policy on a real emulated SDN.

Reproducibility: every random quantity that does NOT depend on the agent's
actions (flows, threats, background load, IDS noise, packet sampling) is drawn
from seed-derived streams, so different policies can be compared on *exactly*
the same scenario (paired evaluation).
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import EnvConfig
from .features import build_state, state_dim
from .threats import SCENARIOS, Threat, sample_threat
from .topology import adjacency_matrix, build_topology, hop_distance_matrix


class RoutingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig | None = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        c = self.cfg
        self.g = build_topology(c)
        self.n = c.n_nodes
        self.edges = [(min(u, v), max(u, v)) for u, v in self.g.edges]
        self.eidx = {e: i for i, e in enumerate(self.edges)}
        self.n_edges = len(self.edges)
        self.cap = np.array([self.g.edges[e]["capacity"] for e in self.edges])
        self.base_delay = np.array([self.g.edges[e]["delay"] for e in self.edges])
        self.adj = adjacency_matrix(self.g)
        self.hopdist = hop_distance_matrix(self.g)
        self.diameter = float(self.hopdist.max())
        # nbr_edge[u, v] = index of link (u, v) or -1
        self.nbr_edge = -np.ones((self.n, self.n), dtype=int)
        for (u, v), i in self.eidx.items():
            self.nbr_edge[u, v] = self.nbr_edge[v, u] = i
        # incident-edge lists for node-level congestion
        self.incident = [np.where(self.nbr_edge[i] >= 0)[0] for i in range(self.n)]
        self.incident_edges = [self.nbr_edge[i, self.incident[i]] for i in range(self.n)]

        self.observation_space = spaces.Box(0.0, 1.0, (state_dim(self.n),), dtype=np.float32)
        self.action_space = spaces.Discrete(self.n)

        self.scenario = "normal"
        self._ready = False

    # ------------------------------------------------------------------ API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(2 ** 31 - 1))
        options = options or {}
        c = self.cfg
        self.seed_ = int(seed)
        self.scenario = options.get("scenario", "normal")
        assert self.scenario in SCENARIOS, self.scenario
        self.n_flows = int(options.get("n_flows", c.flows_per_episode))
        pair_pool = options.get("pair_pool", None)

        rng = np.random.default_rng([self.seed_, 0])
        # --- threat schedule ------------------------------------------------
        if self.scenario == "dynamic":
            self.seg_len = c.dynamic_shift_every
        else:
            self.seg_len = self.n_flows
        n_seg = int(np.ceil(self.n_flows / self.seg_len))
        self.threats: list[Threat] = [sample_threat(self.scenario, self.g, c, rng) for _ in range(n_seg)]
        # --- background load (slow random walk, fixed per seed) ---------------
        base = rng.uniform(*c.background_util, size=self.n_edges)
        walk = np.cumsum(rng.normal(0, 0.02, size=(self.n_flows, self.n_edges)), axis=0)
        self.bg_util = np.clip(base + walk, 0.02, 0.6)
        # --- flows ---------------------------------------------------------------
        union_bad = set().union(*[t.compromised for t in self.threats])
        pool = None
        if pair_pool:
            cand = [i for i in range(self.n) if i not in union_bad]
            pool = []
            while len(pool) < pair_pool:
                s, d = rng.choice(cand, size=2, replace=False)
                if (s, d) not in pool and self.hopdist[s, d] >= 2:
                    pool.append((int(s), int(d)))
        self.flows = []
        for k in range(self.n_flows):
            if pool is not None:
                s, d = pool[int(rng.integers(len(pool)))]
            else:
                bad = self.threats[k // self.seg_len].compromised
                cand = [i for i in range(self.n) if i not in bad]
                while True:
                    s, d = rng.choice(cand, size=2, replace=False)
                    if self.hopdist[s, d] >= 2:
                        break
                s, d = int(s), int(d)
            demand = float(rng.uniform(*c.flow_demand_mbps))
            self.flows.append((s, d, demand))

        self.k = 0
        self.active: list[tuple[int, list[int], float]] = []
        self.flow_log: list[dict] = []
        self.ep_reward = 0.0
        self._begin_flow()
        return self._obs(), self._info()

    def step(self, action: int):
        c = self.cfg
        action = int(action)
        mask = self.action_mask()
        assert mask[action], f"illegal next hop {action} from {self.cur}"
        cur = self.cur
        e = self.nbr_edge[cur, action]
        delay = self.link_delay[e] + self.node_delay[action]
        reward = -c.r_step - c.r_delay * delay - c.r_congestion * max(0.0, self.util[e] - 0.8)
        insecure = action in self.threat.compromised
        if insecure and c.use_security_features:
            reward -= c.r_insecure

        self.path.append(action)
        self.visited[action] = 1.0
        self.hops += 1
        self.secure_hops += 0 if insecure else 1
        self.cur = action

        flow_done, reached = False, False
        if action == self.dst:
            flow_done, reached = True, True
        elif self.hops >= c.max_hops or not self._mask_for(action).any():
            flow_done = True                   # TTL expiry or dead end
        info = {"flow_done": False}
        if flow_done:
            final_r, rec = self._finish_flow(reached)
            reward += final_r
            info = {"flow_done": True, "flow": rec}
            self.k += 1

        self.ep_reward += reward
        terminated = flow_done and self.k >= self.n_flows
        if flow_done and not terminated:
            self._begin_flow()
        obs = self._obs() if not terminated else np.zeros(self.observation_space.shape, np.float32)
        if not terminated:
            info["action_mask"] = self.action_mask()
        return obs, float(reward), terminated, False, info

    # -------------------------------------------------------------- helpers
    def _mask_for(self, node: int) -> np.ndarray:
        return (self.adj[node] > 0) & (self.visited == 0)

    def action_mask(self) -> np.ndarray:
        return self._mask_for(self.cur)

    def _info(self):
        return {"action_mask": self.action_mask(), "scenario": self.scenario}

    def _obs(self) -> np.ndarray:
        row = self.nbr_edge[self.cur]
        link_util = np.where(row >= 0, self.util[np.maximum(row, 0)], 0.0)
        return build_state(self.n, self.cur, self.dst, self.visited, self.ids_scores, link_util,
                           self.node_util, self.hopdist[:, self.dst], self.diameter,
                           use_security=self.cfg.use_security_features)

    # ----------------------------------------------------- network dynamics
    def _begin_flow(self):
        c = self.cfg
        k = self.k
        self.src, self.dst, self.demand = self.flows[k]
        self.threat = self.threats[k // self.seg_len]
        self.active = [a for a in self.active if a[0] > k]

        load = self.bg_util[k] * self.cap
        for _, edges, dem in self.active:
            load[edges] += dem
        for (u, v), mbps in self.threat.dos_load.items():
            load[self.eidx[(u, v)]] += mbps
        self.util = load / self.cap
        u = np.minimum(self.util, 0.97)
        self.link_delay = (self.base_delay + c.queue_scale_ms * u / (1 - u)
                           + c.overload_delay_ms * np.clip(self.util - 1.0, 0, 1.5))
        self.link_loss = (c.base_link_loss
                          + np.where(self.util > 1.0, 1.0 - 1.0 / np.maximum(self.util, 1e-6), 0.0)
                          + 0.02 * np.clip((self.util - 0.9) / 0.1, 0.0, 1.0))
        self.link_loss = np.clip(self.link_loss, 0.0, 0.999)
        self.node_util = np.array([self.util[ie].max() for ie in self.incident_edges])

        self.node_drop = np.zeros(self.n)
        self.node_delay = np.zeros(self.n)
        for b in self.threat.blackholes:
            self.node_drop[b] = c.blackhole_drop_prob
        for v in self.threat.dos_victims:
            self.node_drop[v] = c.dos_victim_loss
            self.node_delay[v] = c.dos_victim_delay_ms

        # noisy security telemetry (anomaly-detector score per switch)
        noise = np.random.default_rng([self.seed_, 1, k]).normal(size=self.n)
        mean = np.full(self.n, c.ids_mean_benign)
        for b in self.threat.compromised:
            mean[b] = c.ids_mean_compromised
        self.ids_scores = np.clip(mean + c.ids_sigma * noise, 0.0, 1.0).astype(np.float32)

        self.cur = self.src
        self.visited = np.zeros(self.n, dtype=np.float32)
        self.visited[self.src] = 1.0
        self.path = [self.src]
        self.hops = 0
        self.secure_hops = 0

    def _finish_flow(self, reached: bool):
        c = self.cfg
        k = self.k
        P = c.packets_per_flow
        path = self.path
        edges = [int(self.nbr_edge[a, b]) for a, b in zip(path[:-1], path[1:])]
        transit = path[1:-1]
        if reached:
            p_ok = float(np.prod(1 - self.link_loss[edges]) * np.prod(1 - self.node_drop[transit])
                         if transit else np.prod(1 - self.link_loss[edges]))
            delivered = int(np.random.default_rng([self.seed_, 2, k]).binomial(P, p_ok))
            frac = delivered / P
            delay = float(self.link_delay[edges].sum() + self.node_delay[transit].sum())
            avail = np.maximum(self.cap[edges] * (1 - self.util[edges]), 0.05 * self.cap[edges])
            thr = min(self.demand, float(avail.min())) * frac
            final_r = c.r_delivery * (2 * frac - 1)
        else:
            delivered, frac, delay, thr = 0, 0.0, float("nan"), 0.0
            final_r = -c.r_fail
        self.active.append((k + c.flow_ttl + 1, edges, self.demand))

        rec = dict(flow=k, src=self.src, dst=self.dst, path=tuple(path), reached=reached,
                   sent=P, delivered=delivered, pdr=frac, delay_ms=delay, throughput_mbps=thr,
                   hops=self.hops, secure_hops=self.secure_hops,
                   threat_active=self.threat.active,
                   hit_compromised=any(x in self.threat.compromised for x in transit))
        self.flow_log.append(rec)
        return final_r, rec
