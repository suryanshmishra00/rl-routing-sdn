**Table I - normal conditions (mean ± std over episodes)**

| Metric | Shortest Path | IDS-aware Shortest Path | RL (DQN) | RL (DQN, 200 ep) | RL (DQN, no security feats) | Oracle (ground truth) |
|---|---|---|---|---|---|---|
| Packet Delivery Ratio (%) | 99.4 ± 0.2 | 99.4 ± 0.2 | 99.3 ± 0.1 | 99.3 ± 0.4 | 98.9 ± 1.5 | 99.5 ± 0.1 |
| End-to-End Delay (ms) | 9.7 ± 1.7 | 9.6 ± 1.5 | 12.5 ± 1.6 | 11.8 ± 1.4 | 11.3 ± 2.1 | 8.8 ± 1.1 |
| Throughput (Mbps) | 19.2 ± 1.2 | 19.4 ± 1.0 | 19.6 ± 1.0 | 19.6 ± 1.0 | 19.5 ± 1.0 | 19.8 ± 1.0 |
| Route Stability (changes/min) | 0.00 ± 0.00 | 0.70 ± 0.35 | 2.72 ± 0.59 | 2.18 ± 0.52 | 1.24 ± 0.65 | 1.21 ± 0.59 |

**Table II - attack conditions (pooled: blackhole, DoS, mixed, dynamic)**

| Metric | Shortest Path | IDS-aware Shortest Path | RL (DQN) | RL (DQN, 200 ep) | RL (DQN, no security feats) | Oracle (ground truth) |
|---|---|---|---|---|---|---|
| Packet Delivery Ratio (%) | 81.8 ± 17.5 | 94.8 ± 4.7 | 93.8 ± 6.3 | 91.0 ± 8.7 | 81.0 ± 17.6 | 99.0 ± 1.6 |
| End-to-End Delay (ms) | 15.2 ± 7.5 | 13.9 ± 5.9 | 15.5 ± 4.8 | 15.5 ± 4.8 | 15.4 ± 6.2 | 10.8 ± 3.2 |
| Throughput (Mbps) | 14.5 ± 3.7 | 17.1 ± 2.5 | 17.3 ± 2.3 | 16.9 ± 2.5 | 14.9 ± 3.6 | 19.1 ± 1.6 |
| Route Stability (changes/min) | 0.00 ± 0.00 | 0.83 ± 0.48 | 2.42 ± 0.64 | 2.12 ± 0.67 | 1.14 ± 0.58 | 1.15 ± 0.59 |

**Table II-blackhole - blackhole attack**

| Metric | Shortest Path | IDS-aware Shortest Path | RL (DQN) | RL (DQN, 200 ep) | RL (DQN, no security feats) | Oracle (ground truth) |
|---|---|---|---|---|---|---|
| Packet Delivery Ratio (%) | 78.5 ± 23.7 | 95.9 ± 4.0 | 93.7 ± 7.2 | 91.6 ± 7.8 | 77.6 ± 20.8 | 99.4 ± 0.2 |
| End-to-End Delay (ms) | 9.3 ± 2.0 | 9.9 ± 2.0 | 12.6 ± 1.8 | 12.3 ± 1.8 | 11.3 ± 2.1 | 9.6 ± 2.0 |
| Throughput (Mbps) | 15.3 ± 4.7 | 18.8 ± 1.4 | 18.4 ± 1.7 | 18.1 ± 1.9 | 15.3 ± 4.2 | 19.7 ± 1.2 |
| Route Stability (changes/min) | 0.00 ± 0.00 | 0.73 ± 0.45 | 2.41 ± 0.70 | 1.98 ± 0.61 | 1.13 ± 0.61 | 1.04 ± 0.54 |

**Table II-dos - dos attack**

| Metric | Shortest Path | IDS-aware Shortest Path | RL (DQN) | RL (DQN, 200 ep) | RL (DQN, no security feats) | Oracle (ground truth) |
|---|---|---|---|---|---|---|
| Packet Delivery Ratio (%) | 89.9 ± 9.5 | 95.8 ± 4.7 | 96.4 ± 4.1 | 95.5 ± 4.3 | 92.2 ± 7.7 | 98.7 ± 2.4 |
| End-to-End Delay (ms) | 19.2 ± 8.8 | 15.8 ± 6.6 | 16.8 ± 5.8 | 17.0 ± 5.4 | 18.2 ± 7.4 | 11.2 ± 4.4 |
| Throughput (Mbps) | 15.3 ± 2.7 | 16.6 ± 2.5 | 17.4 ± 2.3 | 17.2 ± 2.3 | 16.5 ± 2.4 | 19.0 ± 2.0 |
| Route Stability (changes/min) | 0.00 ± 0.00 | 0.71 ± 0.48 | 2.32 ± 0.62 | 2.08 ± 0.61 | 1.03 ± 0.56 | 1.04 ± 0.55 |

**Table II-mixed - mixed attack**

| Metric | Shortest Path | IDS-aware Shortest Path | RL (DQN) | RL (DQN, 200 ep) | RL (DQN, no security feats) | Oracle (ground truth) |
|---|---|---|---|---|---|---|
| Packet Delivery Ratio (%) | 75.6 ± 19.7 | 92.8 ± 5.8 | 90.5 ± 8.0 | 85.1 ± 11.7 | 74.1 ± 22.2 | 98.9 ± 1.4 |
| End-to-End Delay (ms) | 17.1 ± 8.4 | 16.4 ± 7.1 | 17.4 ± 5.7 | 17.4 ± 5.7 | 16.6 ± 6.9 | 11.7 ± 3.2 |
| Throughput (Mbps) | 12.7 ± 4.1 | 15.6 ± 3.0 | 15.8 ± 2.5 | 15.0 ± 2.9 | 13.1 ± 4.4 | 18.7 ± 1.8 |
| Route Stability (changes/min) | 0.00 ± 0.00 | 0.78 ± 0.49 | 2.29 ± 0.65 | 2.05 ± 0.78 | 1.05 ± 0.58 | 1.04 ± 0.65 |

**Table II-dynamic - dynamic attack**

| Metric | Shortest Path | IDS-aware Shortest Path | RL (DQN) | RL (DQN, 200 ep) | RL (DQN, no security feats) | Oracle (ground truth) |
|---|---|---|---|---|---|---|
| Packet Delivery Ratio (%) | 83.1 ± 9.5 | 94.8 ± 3.4 | 94.5 ± 3.3 | 91.7 ± 5.6 | 80.1 ± 9.4 | 98.8 ± 1.4 |
| End-to-End Delay (ms) | 15.1 ± 4.8 | 13.7 ± 4.0 | 15.2 ± 3.0 | 15.2 ± 3.7 | 15.4 ± 4.6 | 10.8 ± 2.2 |
| Throughput (Mbps) | 14.8 ± 2.1 | 17.3 ± 1.4 | 17.5 ± 1.6 | 17.2 ± 1.7 | 14.8 ± 1.8 | 19.0 ± 1.2 |
| Route Stability (changes/min) | 0.00 ± 0.00 | 1.11 ± 0.39 | 2.64 ± 0.53 | 2.36 ± 0.64 | 1.35 ± 0.51 | 1.50 ± 0.47 |


**Paired comparison RL (DQN) vs Shortest Path (PDR)**

| Scenario | PDR gain (pp), mean [95% CI] | Wilcoxon p | RL strictly better in |
|---|---|---|---|
| normal | -0.03 [-0.09, +0.04] | 0.068 | 26% of episodes |
| blackhole | +15.24 [+9.32, +21.60] | 0.00017 | 62% of episodes |
| dos | +6.55 [+4.24, +8.98] | 6.6e-06 | 76% of episodes |
| mixed | +14.90 [+10.07, +19.84] | 8.4e-08 | 80% of episodes |
| dynamic | +11.42 [+8.90, +14.08] | 3.4e-09 | 92% of episodes |
| ALL ATTACKS | +12.03 [+9.88, +14.35] | 3.4e-22 | 78% of episodes |

**Paired comparison RL (DQN) vs IDS-aware Shortest Path (PDR)**

| Scenario | PDR gain (pp), mean [95% CI] | Wilcoxon p | RL strictly better in |
|---|---|---|---|
| normal | -0.05 [-0.10, -0.00] | 0.0043 | 22% of episodes |
| blackhole | -2.18 [-4.12, -0.33] | 0.033 | 32% of episodes |
| dos | +0.65 [-0.17, +1.53] | 0.2 | 56% of episodes |
| mixed | -2.33 [-3.87, -0.73] | 0.009 | 34% of episodes |
| dynamic | -0.34 [-1.25, +0.58] | 0.51 | 44% of episodes |
| ALL ATTACKS | -1.05 [-1.77, -0.36] | 0.034 | 42% of episodes |
