"""Evaluation metrics -- Sec. III-F: PDR, end-to-end delay, throughput, route stability."""
import numpy as np


def episode_metrics(flow_log, cfg) -> dict:
    sent = sum(f["sent"] for f in flow_log)
    deliv = sum(f["delivered"] for f in flow_log)
    delays = [f["delay_ms"] for f in flow_log if f["delivered"] > 0 and not np.isnan(f["delay_ms"])]
    hops = sum(f["hops"] for f in flow_log)
    secure = sum(f["secure_hops"] for f in flow_log)

    # route stability = path changes per minute, averaged over src-dst pairs
    by_pair = {}
    for f in flow_log:
        by_pair.setdefault((f["src"], f["dst"]), []).append(f["path"])
    minutes = len(flow_log) * cfg.flow_interval_s / 60.0
    changes = [sum(1 for a, b in zip(p[:-1], p[1:]) if a != b) / minutes
               for p in by_pair.values() if len(p) >= 2]
    return {
        "pdr_pct": 100.0 * deliv / max(sent, 1),
        "delay_ms": float(np.mean(delays)) if delays else float("nan"),
        "throughput_mbps": float(np.mean([f["throughput_mbps"] for f in flow_log])),
        "route_changes_per_min": float(np.mean(changes)) if changes else 0.0,
        "attack_avoidance": secure / max(hops, 1),
        "flows_through_compromised_pct": 100.0 * np.mean([f["hit_compromised"] for f in flow_log]),
        "reached_pct": 100.0 * np.mean([f["reached"] for f in flow_log]),
    }
