"""Threat model -- Sec. III-B: DoS and blackhole attacks.

* Blackhole : a switch silently drops (almost) all transit packets.
* DoS       : compromised hosts flood a victim switch with high-volume traffic.
              Links on the attacker->victim paths saturate, and the victim's
              control/data plane is exhausted (extra loss and delay).
"""
from dataclasses import dataclass, field
import networkx as nx
import numpy as np

from .config import EnvConfig

SCENARIOS = ("normal", "blackhole", "dos", "mixed", "dynamic")


@dataclass
class Threat:
    blackholes: frozenset = frozenset()
    dos_victims: frozenset = frozenset()
    dos_load: dict = field(default_factory=dict)      # (u,v) with u<v -> Mbps of flood traffic

    @property
    def compromised(self) -> frozenset:
        return self.blackholes | self.dos_victims

    @property
    def active(self) -> bool:
        return bool(self.compromised)


def _benign_connected(g: nx.Graph, bad: set) -> bool:
    good = [n for n in g.nodes if n not in bad]
    return len(good) >= 2 and nx.is_connected(g.subgraph(good))


def _pick_nodes(g, rng, k, exclude, degree_biased=True):
    cand = [n for n in g.nodes if n not in exclude]
    if degree_biased:       # attackers like to hit well-connected switches
        w = np.array([g.degree[n] for n in cand], dtype=float)
        w = 0.5 * w / w.sum() + 0.5 / len(cand)
    else:
        w = np.full(len(cand), 1.0 / len(cand))
    return set(rng.choice(cand, size=k, replace=False, p=w).tolist())


def sample_threat(kind: str, g: nx.Graph, cfg: EnvConfig, rng: np.random.Generator) -> Threat:
    """Sample a threat instance.  We require the benign sub-network to stay
    connected, so that a fully secure route always exists (keeps evaluation fair)."""
    if kind == "normal":
        return Threat()
    for _ in range(200):
        bh, victims, load = set(), set(), {}
        if kind in ("blackhole", "mixed", "dynamic"):
            k = int(rng.integers(cfg.n_blackholes[0], cfg.n_blackholes[1] + 1))
            bh = _pick_nodes(g, rng, k, exclude=set())
        if kind in ("dos", "mixed", "dynamic"):
            kv = int(rng.integers(cfg.n_dos_victims[0], cfg.n_dos_victims[1] + 1))
            victims = _pick_nodes(g, rng, kv, exclude=bh)
        if kind == "dynamic":       # dynamic = random mix of the above per shift
            if rng.random() < 0.5:
                victims = set()
            elif rng.random() < 0.5:
                bh = set()
            if not (bh or victims):
                bh = _pick_nodes(g, rng, 1, exclude=set())
        bad = bh | victims
        if not _benign_connected(g, bad):
            continue
        # DoS flood load on attacker->victim paths
        for v in victims:
            ka = int(rng.integers(cfg.n_dos_attackers[0], cfg.n_dos_attackers[1] + 1))
            attackers = _pick_nodes(g, rng, ka, exclude=bad, degree_biased=False)
            for a in attackers:
                path = nx.shortest_path(g, a, v, weight="delay")
                flood = rng.uniform(*cfg.dos_flood_factor) * cfg.link_capacity_mbps
                for x, y in zip(path[:-1], path[1:]):
                    key = (min(x, y), max(x, y))
                    load[key] = load.get(key, 0.0) + flood / ka
        return Threat(frozenset(bh), frozenset(victims), load)
    raise RuntimeError("could not sample a feasible threat")
