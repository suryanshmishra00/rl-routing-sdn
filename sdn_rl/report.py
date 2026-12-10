"""Create figures and tables from training logs and evaluation results.

Figures mirror the paper: Fig. 2 (smoothed reward), Fig. 3 (epsilon decay),
Fig. 4 (attack-avoidance rate); plus the comparison charts behind Tables I/II.
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from .config import EnvConfig
from .topology import build_topology

ATTACKS = ["blackhole", "dos", "mixed", "dynamic"]
COLORS = {"Shortest Path": "#c0392b", "IDS-aware Shortest Path": "#e67e22", "RL (DQN)": "#2471a3",
          "RL (DQN, no security feats)": "#7f8c8d", "RL (DQN, 200 ep)": "#85c1e9", "Oracle (ground truth)": "#27ae60"}


def smooth(y, w):
    s = pd.Series(y)
    return s.rolling(w, min_periods=1).mean(), s.rolling(w, min_periods=1).std().fillna(0)


def plot_training(log: pd.DataFrame, out: str, prefix="", window=None):
    window = window or max(5, len(log) // 20)
    for key, title, ylabel, fname in [
        ("reward_per_flow", "Smoothed Average Reward per Episode", "Reward per flow", "fig2_reward"),
        ("epsilon", "Epsilon Decay over Episodes", "Epsilon", "fig3_epsilon"),
        ("attack_avoidance", "Smoothed Attack Avoidance Rate per Episode", "Avoidance rate", "fig4_attack_avoidance"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        if key == "epsilon":
            ax.plot(log.episode, log[key], color="#2471a3")
        else:
            y = log[key].interpolate(limit_direction="both")
            m, sd = smooth(y, window)
            ax.plot(log.episode, m, color="#2471a3")
            ax.fill_between(log.episode, m - sd, m + sd, alpha=0.2, color="#2471a3")
        ax.set_xlabel("Episode"); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(os.path.join(out, f"{prefix}{fname}.png"), dpi=150); plt.close(fig)


def plot_comparison(df: pd.DataFrame, out: str):
    metrics = [("pdr_pct", "Packet Delivery Ratio (%)"), ("delay_ms", "End-to-End Delay (ms)"),
               ("throughput_mbps", "Throughput (Mbps)"), ("route_changes_per_min", "Route changes / min")]
    scen = ["normal"] + ATTACKS
    pols = list(df.policy.unique())
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    w = 0.8 / len(pols)
    for ax, (m, lab) in zip(axes.ravel(), metrics):
        for i, p in enumerate(pols):
            sub = df[df.policy == p].groupby("scenario")[m]
            mean = sub.mean().reindex(scen)
            ci = (1.96 * sub.std() / np.sqrt(sub.count())).reindex(scen)
            ax.bar(np.arange(len(scen)) + i * w, mean, w, yerr=ci, label=p, capsize=2,
                   color=COLORS.get(p), edgecolor="white", linewidth=.5)
        ax.set_xticks(np.arange(len(scen)) + 0.4 - w / 2); ax.set_xticklabels(scen)
        ax.set_ylabel(lab); ax.grid(axis="y", alpha=.3)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(pols), fontsize=8, frameon=False)
    fig.suptitle("Routing performance by scenario (mean +/- 95% CI over paired episodes)")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(out, "fig5_comparison.png"), dpi=150); plt.close(fig)


def plot_topology(out: str):
    g = build_topology(EnvConfig())
    pos = nx.spring_layout(g, seed=3)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    nx.draw_networkx(g, pos, ax=ax, node_size=[120 + 60 * g.degree[n] for n in g], node_color="#85c1e9",
                     edge_color="#aab7b8", font_size=8)
    ax.set_title("20-node scale-free (Barabasi-Albert) topology"); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_topology.png"), dpi=150); plt.close(fig)


def _fmt(m, s=None, d=1):
    return f"{m:.{d}f}" if s is None else f"{m:.{d}f} ± {s:.{d}f}"


def tables_markdown(df: pd.DataFrame) -> str:
    rows = [("Packet Delivery Ratio (%)", "pdr_pct", 1), ("End-to-End Delay (ms)", "delay_ms", 1),
            ("Throughput (Mbps)", "throughput_mbps", 1), ("Route Stability (changes/min)", "route_changes_per_min", 2)]
    pols = list(df.policy.unique())

    def table(sub, title):
        out = [f"**{title}**", "", "| Metric | " + " | ".join(pols) + " |", "|---|" + "---|" * len(pols)]
        for lab, key, d in rows:
            cells = []
            for p in pols:
                x = sub[sub.policy == p][key]
                cells.append(_fmt(x.mean(), x.std(), d))
            out.append(f"| {lab} | " + " | ".join(cells) + " |")
        return "\n".join(out) + "\n"

    md = [table(df[df.scenario == "normal"], "Table I - normal conditions (mean ± std over episodes)"),
          table(df[df.scenario.isin(ATTACKS)], "Table II - attack conditions (pooled: blackhole, DoS, mixed, dynamic)")]
    for sc in ATTACKS:
        md.append(table(df[df.scenario == sc], f"Table II-{sc} - {sc} attack"))
    return "\n".join(md)


def paired_stats(df: pd.DataFrame, rl="RL (DQN)", base="Shortest Path") -> str:
    lines = ["| Scenario | PDR gain (pp), mean [95% CI] | Wilcoxon p | RL strictly better in |", "|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for sc in ["normal"] + ATTACKS + ["ALL ATTACKS"]:
        sub = df[df.scenario.isin(ATTACKS)] if sc == "ALL ATTACKS" else df[df.scenario == sc]
        a = sub[sub.policy == rl].set_index(["scenario", "seed"]).pdr_pct
        b = sub[sub.policy == base].set_index(["scenario", "seed"]).pdr_pct
        d = (a - b.reindex(a.index)).dropna().values
        boot = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        try:
            p = stats.wilcoxon(d).pvalue
        except ValueError:
            p = float("nan")
        lines.append(f"| {sc} | {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | {p:.2g} | {np.mean(d > 0) * 100:.0f}% of episodes |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--paper-log", default="results/paper_200ep/dqn_200_training_log.csv")
    a = ap.parse_args()
    figs = os.path.join(a.results, "figures"); os.makedirs(figs, exist_ok=True)

    plot_topology(figs)
    log = pd.read_csv(os.path.join(a.results, "dqn_training_log.csv"))
    plot_training(log, figs)
    if os.path.exists(a.paper_log):
        plot_training(pd.read_csv(a.paper_log), figs, prefix="paper200_", window=10)
    ev = os.path.join(a.results, "eval_episodes.csv")
    if os.path.exists(ev):
        df = pd.read_csv(ev)
        plot_comparison(df, figs)
        with open(os.path.join(a.results, "results_tables.md"), "w") as f:
            f.write(tables_markdown(df) + "\n\n**Paired comparison RL (DQN) vs Shortest Path (PDR)**\n\n"
                    + paired_stats(df) + "\n\n**Paired comparison RL (DQN) vs IDS-aware Shortest Path (PDR)**\n\n"
                    + paired_stats(df, base="IDS-aware Shortest Path") + "\n")
    print("figures ->", figs)


if __name__ == "__main__":
    main()
