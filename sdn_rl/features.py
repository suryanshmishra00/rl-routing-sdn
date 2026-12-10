"""State encoding for the MDP (Sec. III-C).

The same function is used by the simulator and by the Ryu controller, so the
trained Q-network sees exactly the same feature layout at training and
deployment time.

State (7 blocks of N values, N = number of switches):
    0  current node          one-hot                      (position of the packet)
    1  destination node      one-hot                      (position of the destination)
    2  hop distance to dst   d(i, dst) / diameter         (topology feature)
    3  visited mask          1 if node already on path    (loop avoidance)
    4  security score        IDS / anomaly score in [0,1] (attack indicators)
    5  link utilisation      util(cur, i) for neighbours  (link status: bandwidth/utilisation)
    6  node congestion       max util of links at node i  (congestion indicators)
"""
import numpy as np

N_BLOCKS = 7


def state_dim(n_nodes: int) -> int:
    return N_BLOCKS * n_nodes


def build_state(n, cur, dst, visited, ids_scores, link_util_from_cur, node_util,
                dist_to_dst, diameter, use_security=True) -> np.ndarray:
    s = np.zeros(N_BLOCKS * n, dtype=np.float32)
    s[cur] = 1.0
    s[n + dst] = 1.0
    s[2 * n:3 * n] = dist_to_dst / max(diameter, 1.0)
    s[3 * n:4 * n] = visited
    if use_security:
        s[4 * n:5 * n] = ids_scores
    s[5 * n:6 * n] = np.clip(link_util_from_cur, 0.0, 2.0) / 2.0
    s[6 * n:7 * n] = np.clip(node_util, 0.0, 2.0) / 2.0
    return s
