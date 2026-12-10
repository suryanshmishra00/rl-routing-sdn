"""Robustness across independent training runs (different RNG seeds)."""
import glob
import os

import pandas as pd

from .baselines import DQNPolicy, IDSAwareShortestPath, ShortestPath
from .config import EnvConfig
from .dqn import DQNAgent
from .evaluate import evaluate
from .report import ATTACKS


def main(results="results", seeds_eval=50):
    models = {"seed 0": os.path.join(results, "dqn_model.npz")}
    for p in sorted(glob.glob(os.path.join(results, "seeds", "dqn_s*_model.npz"))):
        models["seed " + os.path.basename(p).split("_s")[1].split("_")[0]] = p
    agents = {k: DQNAgent.load(v) for k, v in models.items()}
    df = evaluate(EnvConfig(), lambda env: [ShortestPath(env), IDSAwareShortestPath()] +
                  [DQNPolicy(a, f"RL ({k})") for k, a in agents.items()], n_seeds=seeds_eval, verbose=False)
    rows = []
    for pol, sub in df.groupby("policy", sort=False):
        att = sub[sub.scenario.isin(ATTACKS)]
        rows.append({"policy": pol,
                     "normal PDR %": sub[sub.scenario == "normal"].pdr_pct.mean(),
                     "attack PDR % (pooled)": att.pdr_pct.mean(),
                     "attack throughput Mbps": att.throughput_mbps.mean(),
                     "attack delay ms": att.delay_ms.mean()})
    out = pd.DataFrame(rows).round(2)
    out.to_csv(os.path.join(results, "seed_study.csv"), index=False)
    print(out.to_markdown(index=False))


if __name__ == "__main__":
    main()
