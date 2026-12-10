"""Central configuration.  Every value that the paper specifies is marked [paper]."""
from dataclasses import dataclass, field, asdict


@dataclass
class EnvConfig:
    # ---- Topology  (Sec. III-A) --------------------------------------------
    n_nodes: int = 20               # [paper] 20-node topology
    ba_m: int = 2                   # [paper] scale-free (Barabasi-Albert) attachment
    topo_seed: int = 7
    link_capacity_mbps: float = 100.0
    link_delay_ms: tuple = (1.0, 6.0)   # base propagation delay range per link

    # ---- Traffic -----------------------------------------------------------
    flows_per_episode: int = 30         # "for each flow f in episode" (Alg. 1)
    flow_interval_s: float = 2.0        # inter-arrival time (used for route-changes/min)
    flow_demand_mbps: tuple = (10.0, 30.0)
    flow_ttl: int = 3                   # a flow keeps its load on links for N more flows
    background_util: tuple = (0.05, 0.30)
    packets_per_flow: int = 100
    max_hops: int = 12                  # TTL

    # ---- Link / node model -------------------------------------------------
    base_link_loss: float = 0.002
    queue_scale_ms: float = 0.8         # M/M/1-style queueing delay scale
    overload_delay_ms: float = 25.0     # extra delay once utilisation > 1

    # ---- Threat model  (Sec. III-B) ---------------------------------------
    n_blackholes: tuple = (1, 3)        # [paper] blackhole: node silently drops packets
    blackhole_drop_prob: float = 0.95
    n_dos_victims: tuple = (1, 2)       # [paper] DoS: high-volume traffic exhausts resources
    n_dos_attackers: tuple = (2, 3)
    dos_flood_factor: tuple = (1.0, 1.6)    # flood volume / link capacity
    dos_victim_loss: float = 0.35           # CPU/TCAM exhaustion of the victim switch
    dos_victim_delay_ms: float = 15.0
    dynamic_shift_every: int = 10       # 'dynamic' scenario: attack moves every N flows

    # ---- Security telemetry (what the controller can observe) ---------------
    # Noisy per-node "suspicion score" (IDS / port-stats anomaly detector).
    ids_mean_benign: float = 0.10
    ids_mean_compromised: float = 0.80
    ids_sigma: float = 0.25

    # ---- Reward  (Sec. III-C: reward packet delivery & efficiency, penalise
    #               loss, latency and use of compromised / insecure paths) ----
    r_delivery: float = 10.0        # final reward = r_delivery * (2*delivered_fraction - 1)
    r_step: float = 0.2             # per-hop cost
    r_delay: float = 0.03           # per ms of hop delay
    r_congestion: float = 2.0       # * max(0, util - 0.8)
    r_insecure: float = 2.0         # entering a compromised node
    r_fail: float = 10.0            # loop / dead end / TTL expiry
    use_security_features: bool = True   # False => ablation (no IDS features, no insecure penalty)


@dataclass
class DQNConfig:
    hidden: tuple = (128, 128)
    gamma: float = 0.95
    lr: float = 5e-4
    batch_size: int = 64
    buffer_size: int = 50_000
    warmup_steps: int = 500
    train_every: int = 1
    target_update_every: int = 200      # [paper] "every C steps, update target network"
    grad_clip: float = 5.0
    eps_start: float = 1.0              # [paper]
    eps_end: float = 0.2                # [paper] decays to ~0.2 over the training run


@dataclass
class TrainConfig:
    episodes: int = 1500                # paper uses 200; see README (200 is under-trained here)
    seed: int = 0
    scenario_mix: dict = field(default_factory=lambda: {
        "normal": 0.15, "blackhole": 0.30, "dos": 0.20, "mixed": 0.20, "dynamic": 0.15})
    out_dir: str = "results"


def to_dict(*cfgs):
    out = {}
    for c in cfgs:
        out[type(c).__name__] = asdict(c)
    return out
