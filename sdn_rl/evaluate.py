"""Comparative evaluation -- Sec. III-F: RL routing vs. conventional routing,
under normal and attack conditions (paired scenarios, many seeds)."""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .baselines import DQNPolicy, IDSAwareShortestPath, OracleSecure, ShortestPath
from .config import EnvConfig
from .dqn import DQNAgent
from .env import RoutingEnv
from .metrics import episode_metrics

EVAL_SCENARIOS = ("normal", "blackhole", "dos", "mixed", "dynamic")
EVAL_SEED_BASE = 1_000_000          # disjoint from training seeds


def run_policy(env: RoutingEnv, policy, scenario: str, seeds, n_flows=40, pair_pool=6) -> pd.DataFrame:
    rows = []
    for s in seeds:
        obs, info = env.reset(seed=int(s), options={"scenario": scenario, "n_flows": n_flows,
                                                    "pair_pool": pair_pool})
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(policy.select(env, obs))
            done = term or trunc
        m = episode_metrics(env.flow_log, env.cfg)
        m.update(seed=int(s), scenario=scenario, policy=policy.name,
                 reward_per_flow=env.ep_reward / env.n_flows)
        rows.append(m)
    return pd.DataFrame(rows)


def evaluate(env_cfg: EnvConfig, policies_fn, n_seeds=50, scenarios=EVAL_SCENARIOS, verbose=True):
    env = RoutingEnv(env_cfg)
    policies = policies_fn(env)
    frames = []
    seeds = range(EVAL_SEED_BASE, EVAL_SEED_BASE + n_seeds)
    for sc in scenarios:
        for pol in policies:
            frames.append(run_policy(env, pol, sc, seeds))
            if verbose:
                print(f"  evaluated {pol.name:28s} on {sc}", flush=True)
    return pd.concat(frames, ignore_index=True)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["pdr_pct", "delay_ms", "throughput_mbps", "route_changes_per_min",
            "attack_avoidance", "flows_through_compromised_pct", "reward_per_flow"]
    g = df.groupby(["scenario", "policy"], sort=False)[cols]
    mean, std = g.mean(), g.std()
    out = mean.copy()
    out.columns = [c + "_mean" for c in cols]
    for c in cols:
        out[c + "_std"] = std[c]
    return out.reset_index()


def main():
    p = argparse.ArgumentParser(description="Evaluate trained DQN against baselines")
    p.add_argument("--model", default="results/dqn_model.npz")
    p.add_argument("--ablation-model", default="results/dqn_nosec_model.npz",
                   help="optional model trained with --no-security")
    p.add_argument("--short-model", default="results/paper_200ep/dqn_200_model.npz",
                   help="optional model trained for only 200 episodes (paper setting)")
    p.add_argument("--seeds", type=int, default=50)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    env_cfg = EnvConfig()
    agent = DQNAgent.load(args.model)
    abl = DQNAgent.load(args.ablation_model) if args.ablation_model and os.path.exists(args.ablation_model) else None
    short = DQNAgent.load(args.short_model) if args.short_model and os.path.exists(args.short_model) else None

    def policies(env):
        pl = [ShortestPath(env), IDSAwareShortestPath(), DQNPolicy(agent, "RL (DQN)")]
        if short is not None:
            pl.append(DQNPolicy(short, "RL (DQN, 200 ep)"))
        if abl is not None:
            pl.append(DQNPolicy(abl, "RL (DQN, no security feats)"))
        pl.append(OracleSecure())
        return pl

    df = evaluate(env_cfg, policies, n_seeds=args.seeds)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "eval_episodes.csv"), index=False)
    summ = summarise(df)
    summ.to_csv(os.path.join(args.out, "eval_summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summ[["scenario", "policy", "pdr_pct_mean", "delay_ms_mean", "throughput_mbps_mean",
                "route_changes_per_min_mean"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
