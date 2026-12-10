# RL-based Adaptive Routing in SDN under Security Threats

Implementation and evaluation of the framework described in *"Reinforcement Learning-based Adaptive Routing in Software Defined Networks under Security Threats"* (Benazir M, Vani Ganiger, Varsha I Pattanshetty; Grenze IJET, Jan 2026). The code follows the paper's **Methodology (Sec. III)** section by section.

A DQN agent inside the SDN controller chooses the next hop for every flow. It sees link utilisation, congestion and noisy security telemetry, and learns to route around blackhole and DoS-affected switches.

> **Read this first: what is and isn't validated**
> * Training and evaluation run on a **lightweight analytic network model** (Gym environment), not a packet-level emulator. It is calibrated to be physically sensible (queueing delay, congestion loss, blackhole drops, flood saturation) but it is still a model.
> * The **Ryu controller app, Mininet topology, attack scripts and experiment runner are written but have not been executed**: the development sandbox had no Mininet, Open vSwitch or Ryu. They are syntax-checked only. The routing logic they call (`PathPlanner`) *is* unit-tested against the simulator.
> * Numbers below come from this code. I did **not** tune anything to reproduce the paper's table values.

---

## 1. Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # 20 tests, ~1 s

python -m sdn_rl.train --episodes 1500         # train main model (~3.5 min, 1 CPU core)
python -m sdn_rl.evaluate --seeds 50           # paired evaluation, 5 scenarios x all policies
python -m sdn_rl.report                        # figures + tables -> results/
./run_all.sh                                   # everything incl. ablation, 200-ep run, extra seeds (~20 min)
```

Trained artefacts are already in `results/` (model `dqn_model.npz`, logs, tables, figures).

## 2. How the code maps to the paper's methodology

| Paper section | Implementation |
|---|---|
| **III-A** Network simulation & topology: 20-node scale-free graph, Mininet, Ryu | `sdn_rl/topology.py` (Barabási–Albert, m=2, per-link capacity/delay). Mininet/Ryu: `deployment/` |
| **III-B** Threat modelling: DoS & blackhole, injected dynamically during training and evaluation | `sdn_rl/threats.py`: blackhole (switch silently drops ~95%), DoS (flood saturates attacker→victim links; victim switch loses packets and adds delay). Scenarios: `normal`, `blackhole`, `dos`, `mixed`, `dynamic` (attack set re-sampled every 10 flows) |
| **III-C** MDP: state (src/dst, link status, congestion, security indicators), action = next hop, reward promotes delivery/efficiency and penalises loss, latency, insecure paths; OpenAI Gym | `sdn_rl/env.py` (`gymnasium.Env`), `sdn_rl/features.py` (140-dim state), reward terms in `sdn_rl/config.py` |
| **III-D** DQN with target network, experience replay, ε-greedy; Algorithm 1 | `sdn_rl/dqn.py`, `sdn_rl/train.py` (loss `E[(y−Q)²]`, `y = r + γ max Q'`, target sync every C steps, ε: 1.0→0.2) |
| **III-E** Real-time integration: controller queries trained Q-network per flow | `sdn_rl/controller_logic.py` (`PathPlanner`), `deployment/ryu_rl_router.py` |
| **III-F** Evaluation vs shortest path: PDR, delay, throughput, route stability; normal + attack | `sdn_rl/evaluate.py`, `sdn_rl/metrics.py`, `sdn_rl/report.py` |

### MDP details

* **Step** = one routing decision at switch `cur`; **flow** = steps from source to destination; **episode** = 30 flows under one scenario (Algorithm 1's "for each flow f in episode").
* **State** (7 blocks × 20 nodes): current node, destination, hop distance to destination, visited mask, per-node security score, utilisation of links at the current node, per-node congestion.
* **Action**: next-hop node id, masked to unvisited neighbours (loop-free routes).
* **Security telemetry**: a per-switch anomaly score (benign ≈ 0.1, compromised ≈ 0.8, σ = 0.25), i.e. an imperfect IDS (~88% detection, ~5% false alarms). The agent never sees ground truth.
* **Reward** per hop: `−0.2 − 0.03·delay_ms − 2·max(0, util−0.8) − 2·[next hop compromised]`; at flow end `+10·(2·delivered_fraction − 1)`, or `−10` for dead end / TTL. (The insecure-path penalty uses simulator ground truth during training; in deployment the loss term reflects measured delivery.)

## 3. Results

Evaluation: 50 paired episodes × 5 scenarios (identical flows, threats, background load and telemetry noise for every policy), 40 flows each, evaluation seeds disjoint from training seeds. Values are mean ± std over episodes. Full tables: `results/results_tables.md`; figure: `results/figures/fig5_comparison.png`.

**Table I: normal conditions**

| Metric | Shortest Path | RL (DQN) |
|---|---|---|
| Packet Delivery Ratio (%) | 99.4 ± 0.2 | 99.3 ± 0.1 |
| End-to-End Delay (ms) | 9.7 ± 1.7 | 12.5 ± 1.6 |
| Throughput (Mbps) | 19.2 ± 1.2 | 19.6 ± 1.0 |
| Route changes / min | 0.00 | 2.72 ± 0.59 |

**Table II: attack conditions (pooled: blackhole, DoS, mixed, dynamic)**

| Metric | Shortest Path | IDS-aware SP (extra baseline) | RL (DQN) | Oracle (upper bound) |
|---|---|---|---|---|
| Packet Delivery Ratio (%) | 81.8 ± 17.5 | 94.8 ± 4.7 | **93.8 ± 6.3** | 99.0 ± 1.6 |
| End-to-End Delay (ms) | 15.2 ± 7.5 | 13.9 ± 5.9 | 15.5 ± 4.8 | 10.8 ± 3.2 |
| Throughput (Mbps) | 14.5 ± 3.7 | 17.1 ± 2.5 | 17.3 ± 2.3 | 19.1 ± 1.6 |
| Route changes / min | 0.00 | 0.83 | 2.42 ± 0.64 | 1.15 |

**Paired PDR gain of RL over static shortest path** (95% bootstrap CI, Wilcoxon signed-rank): blackhole +15.2 pp, DoS +6.6 pp, mixed +14.9 pp, dynamic +11.4 pp, all attacks pooled **+12.0 pp [+9.9, +14.4], p ≈ 3·10⁻²²**. Under normal conditions the difference is −0.03 pp (no meaningful loss).

### What the results do and do not show

* ✅ **RL strongly outperforms static shortest-path routing under attack** (PDR and throughput), and costs essentially nothing in PDR when there is no attack, which is the paper's central claim.
* ✅ **Slightly higher delay under normal conditions** (12.5 vs 9.7 ms), consistent with the paper's note about learning overhead. Measured cause: RL routes are longer on average (3.12 vs 2.69 hops in the normal scenario), because the agent trades some path length for lower congestion and attack risk.
* ⚠️ **RL does *not* beat a simple IDS-aware shortest-path heuristic** that uses the same telemetry (RL is ~1 pp lower pooled, p = 0.034; ahead on DoS, not significant). The paper does not include this baseline. The RL advantage is over *static* routing, not over "detector + reroute".
* ⚠️ **Not reproduced: lower delay and fewer route changes under attack.** RL delay is about equal to shortest path (15.5 vs 15.2 ms; static SP's delay is only measured on packets that survive), and static SP never changes routes by construction, so it has 0 changes/min, whereas RL changes routes 2.4×/min. The paper's table (RL 3 vs SP 5 changes/min) implies a different definition.
* ⚠️ **The security signal is what makes it work.** The ablation trained without IDS features and without the insecure-path penalty (`--no-security`) reaches only 81.0% pooled attack PDR, the same as static routing. Results depend on telemetry quality (`ids_sigma` in `EnvConfig`).
* ⚠️ **200 episodes (the paper's setting) is under-trained here**: 91.0% pooled attack PDR (`results/paper_200ep/`) vs 93.8% at 1500 episodes (the default). The reward curve is still rising at episode 200; training curves are in `results/figures/` (`fig2/3/4`, and `paper200_*` for the 200-episode run).
* **Training-seed robustness**: three independent training runs give 93.8 / 93.9 / 93.0% pooled attack PDR (`results/seed_study.csv`).

Differences from the paper's numbers (e.g. 88.4% vs 63.7% PDR under attack) are expected, since the topology, load, attack strength and telemetry model are not specified in the paper and are my assumptions (all in `sdn_rl/config.py`).

## 4. Deployment on Mininet + Ryu (not run in the development sandbox)

Requirements: Ubuntu with Mininet, Open vSwitch, `iperf`, Ryu 4.34 (Python ≤ 3.9 for Ryu), and `numpy` for the controller's Python. The controller only needs `sdn_rl/{dqn,features,config,controller_logic}.py` and NumPy.

```bash
# Terminal 1: controller   (RL_MODE=sp gives the shortest-path baseline for A/B runs)
RL_MODE=rl PYTHONPATH=. RL_MODEL=results/dqn_model.npz RL_TOPOLOGY=results/topology.json \
  ryu-manager --observe-links deployment/ryu_rl_router.py

# Terminal 2: network + attack + measurements
sudo -E PYTHONPATH=deployment:. python3 deployment/run_experiment.py --scenario blackhole --label rl
sudo -E PYTHONPATH=deployment:. python3 deployment/run_experiment.py --scenario dos       --label rl
# interactive: sudo python3 deployment/mininet_topology.py --topology results/topology.json
```

How it works: the app proxy-answers ARP, polls port statistics every 2 s to derive link utilisation and a per-switch anomaly score (packets-in ≫ packets-out → blackhole suspicion; saturated links → flood suspicion), and on each new flow asks `PathPlanner` for a route, then installs flow entries along it. Decisions are logged to `rl_decisions.jsonl`. Blackholes are injected as priority-1000 drop rules; DoS as `iperf` UDP floods.

Expect to need some debugging on first run, and expect results to differ from the simulator. The anomaly-score heuristics in `_refresh_scores` mimic the simulator's score semantics but are not calibrated. The DoS emulation saturates links but does not exhaust the victim switch's CPU.

## 5. Project layout

```
sdn_rl/            config, topology, threats, env (Gym), features, dqn (NumPy), train, baselines,
                   metrics, evaluate, report, seed_study, controller_logic
deployment/        ryu_rl_router.py, mininet_topology.py, run_experiment.py
tests/             env invariants, numerical gradient check, DQN sanity, planner == simulator policy
results/           models, logs, eval_*.csv, results_tables.md, figures/, paper_200ep/, seeds/
run_all.sh         full reproduction
```

CLI options: `train --episodes N --seed S --eps-end X --no-security --out DIR --tag NAME`; `evaluate --seeds N --model PATH`.

## 6. Design decisions and caveats

* **DQN, not tabular Q-learning.** The paper's introduction says "Q-learning agent" while Sec. III-D and Algorithm 1 specify DQN; I implemented DQN. Its loss is MSE as written in the algorithm.
* **NumPy instead of PyTorch**: no framework was available in the sandbox, and it keeps the controller dependency-free. Backprop is verified against numerical gradients (`tests/test_dqn.py`). A framework would be faster for much larger networks.
* **Hop-distance-to-destination** is part of the state (a topology feature the controller knows) to make learning feasible in a few thousand episodes.
* **Bootstrapping stops at flow end** (flows are independent decisions), and routes are loop-free via the visited mask.
* **Route stability** is defined here as path changes per minute for repeated source–destination pairs (6 pairs, 2 s between flows).
* **Limits**: single 20-node topology; one DoS/blackhole model; synthetic IDS noise; throughput/delay from analytic formulas; no controller-failure or control-plane attack modelling (the paper's abstract mentions control-plane vulnerabilities, but its experiments only model data-plane DoS and blackholes, as does this code).
* Reference list in the source PDF is garbled (stray text in refs [3]–[4]); not relevant to the code.
