"""Scale-free (Barabasi-Albert) SDN topology  -- Sec. III-A of the paper."""
import json
import networkx as nx
import numpy as np

from .config import EnvConfig


def build_topology(cfg: EnvConfig) -> nx.Graph:
    """Connected scale-free graph with per-link capacity and base delay."""
    g = nx.barabasi_albert_graph(cfg.n_nodes, cfg.ba_m, seed=cfg.topo_seed)
    rng = np.random.default_rng(cfg.topo_seed)
    for u, v in g.edges:
        g.edges[u, v]["capacity"] = float(cfg.link_capacity_mbps)
        g.edges[u, v]["delay"] = float(rng.uniform(*cfg.link_delay_ms))
    assert nx.is_connected(g)
    return g


def hop_distance_matrix(g: nx.Graph) -> np.ndarray:
    n = g.number_of_nodes()
    d = np.zeros((n, n), dtype=np.float32)
    for s, lengths in nx.all_pairs_shortest_path_length(g):
        for t, l in lengths.items():
            d[s, t] = l
    return d


def adjacency_matrix(g: nx.Graph) -> np.ndarray:
    return nx.to_numpy_array(g, nodelist=sorted(g.nodes), dtype=np.float32)


def export_topology(g: nx.Graph, path: str):
    """JSON consumed by deployment/mininet_topology.py and the Ryu app."""
    data = {
        "nodes": sorted(g.nodes),
        "links": [{"u": int(u), "v": int(v),
                   "capacity_mbps": g.edges[u, v]["capacity"],
                   "delay_ms": round(g.edges[u, v]["delay"], 3)} for u, v in g.edges],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
