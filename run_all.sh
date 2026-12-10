#!/usr/bin/env bash
# Reproduce everything: train (main + paper-setting 200 ep + ablation + 2 extra seeds), evaluate, report.
# Total ~20 min on one CPU core.  Use  EPISODES=300 ./run_all.sh  for a quick smoke run.
set -e
E=${EPISODES:-1500}
mkdir -p results/paper_200ep results/seeds
python -m pytest -q tests
python -m sdn_rl.train --episodes $E --out results --tag dqn
python -m sdn_rl.train --episodes 200 --out results/paper_200ep --tag dqn_200
python -m sdn_rl.train --episodes $E --no-security --out results --tag dqn_nosec
python -m sdn_rl.train --episodes $E --seed 1 --out results/seeds --tag dqn_s1
python -m sdn_rl.train --episodes $E --seed 2 --out results/seeds --tag dqn_s2
python -m sdn_rl.evaluate --seeds 50 --out results
python -m sdn_rl.report
python -m sdn_rl.seed_study
