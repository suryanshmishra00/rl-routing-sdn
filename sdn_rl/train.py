"""Training loop -- Algorithm 1 (Reinforcement-Learning-Based Secure Routing)."""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import DQNConfig, EnvConfig, TrainConfig, to_dict
from .dqn import DQNAgent
from .env import RoutingEnv
from .topology import export_topology


def train(env_cfg: EnvConfig, dqn_cfg: DQNConfig, tr: TrainConfig, tag: str = "dqn", verbose=True):
    env = RoutingEnv(env_cfg)
    agent = DQNAgent(env.observation_space.shape[0], env.n, dqn_cfg, seed=tr.seed)
    rng = np.random.default_rng(tr.seed + 12345)
    names, probs = zip(*tr.scenario_mix.items())
    probs = np.array(probs) / np.sum(probs)

    # epsilon decays geometrically from eps_start to eps_end over the run
    decay = (dqn_cfg.eps_end / dqn_cfg.eps_start) ** (1.0 / max(tr.episodes - 1, 1))
    eps = dqn_cfg.eps_start
    rows, t0 = [], time.time()
    for ep in range(tr.episodes):
        scenario = str(rng.choice(names, p=probs))
        obs, info = env.reset(seed=int(rng.integers(2 ** 31 - 1)), options={"scenario": scenario})
        mask = info["action_mask"]
        losses, done = [], False
        while not done:
            a = agent.act(obs, mask, eps)
            obs2, r, term, trunc, info = env.step(a)
            flow_done = info["flow_done"]
            mask2 = info.get("action_mask", np.zeros(env.n, bool))
            agent.remember(obs, a, r, obs2, flow_done, mask2)   # bootstrap stops at flow end
            loss = agent.train_step()
            if loss is not None and not np.isnan(loss):
                losses.append(loss)
            obs, mask, done = obs2, mask2, term or trunc

        log = env.flow_log
        atk = [f for f in log if f["threat_active"]]
        hops = sum(f["hops"] for f in atk)
        avoid = sum(f["secure_hops"] for f in atk) / hops if hops else float("nan")
        sent = sum(f["sent"] for f in log)
        rows.append(dict(episode=ep, scenario=scenario, epsilon=eps,
                         reward_per_flow=env.ep_reward / env.n_flows,
                         attack_avoidance=avoid,
                         pdr_pct=100 * sum(f["delivered"] for f in log) / sent,
                         loss=float(np.mean(losses)) if losses else float("nan")))
        eps = max(dqn_cfg.eps_end, eps * decay)
        if verbose and (ep % 20 == 0 or ep == tr.episodes - 1):
            w = pd.DataFrame(rows[-20:])
            print(f"[{tag}] ep {ep:4d}/{tr.episodes}  eps={rows[-1]['epsilon']:.2f}  "
                  f"R/flow={w.reward_per_flow.mean():6.2f}  PDR={w.pdr_pct.mean():5.1f}%  "
                  f"avoid={w.attack_avoidance.mean():.2f}  loss={w.loss.mean():.3f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return agent, pd.DataFrame(rows), env


def main():
    p = argparse.ArgumentParser(description="Train the DQN secure-routing agent")
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="dqn")
    p.add_argument("--no-security", action="store_true",
                   help="ablation: hide IDS scores from the state and drop the insecure-path penalty")
    p.add_argument("--eps-end", type=float, default=None)
    args = p.parse_args()

    env_cfg = EnvConfig(use_security_features=not args.no_security)
    dqn_cfg = DQNConfig() if args.eps_end is None else DQNConfig(eps_end=args.eps_end)
    tr = TrainConfig(episodes=args.episodes, seed=args.seed, out_dir=args.out)
    os.makedirs(args.out, exist_ok=True)

    agent, log, env = train(env_cfg, dqn_cfg, tr, tag=args.tag)
    agent.save(os.path.join(args.out, f"{args.tag}_model.npz"),
               extra={"episodes": tr.episodes, "use_security_features": env_cfg.use_security_features})
    log.to_csv(os.path.join(args.out, f"{args.tag}_training_log.csv"), index=False)
    with open(os.path.join(args.out, f"{args.tag}_config.json"), "w") as f:
        json.dump(to_dict(env_cfg, dqn_cfg, tr), f, indent=2, default=str)
    export_topology(env.g, os.path.join(args.out, "topology.json"))
    print("saved model, log, config and topology to", args.out)


if __name__ == "__main__":
    main()
