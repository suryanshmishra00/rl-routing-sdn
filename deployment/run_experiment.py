"""Run the Sec. III-F evaluation on Mininet + Ryu and write a CSV of per-flow results.

Terminal 1:  RL_MODE=rl|sp  PYTHONPATH=. ryu-manager --observe-links deployment/ryu_rl_router.py
Terminal 2:  sudo -E PYTHONPATH=. python3 deployment/run_experiment.py --scenario blackhole --label rl

Per flow we measure: packet delivery ratio and one-way delay (ping, 40 packets),
and throughput (iperf UDP, 3 s).  Compromised nodes are never used as endpoints.
"""
import argparse
import csv
import random
import re
import time

import networkx as nx

from mininet_topology import build_net, start_blackhole, start_dos, stop_blackhole, stop_dos


def benign_pairs(topo_json, bad, k, rng):
    import json
    topo = json.load(open(topo_json))
    g = nx.Graph([(l["u"], l["v"]) for l in topo["links"]])
    good = [n for n in g if n not in bad]
    pairs = []
    while len(pairs) < k:
        s, d = rng.sample(good, 2)
        if nx.shortest_path_length(g, s, d) >= 2:
            pairs.append((s, d))
    return pairs, g


def measure(net, s, d, n_ping=40):
    hs, hd = net.get("h%d" % s), net.get("h%d" % d)
    out = hs.cmd("ping -c %d -i 0.1 -W 1 %s" % (n_ping, hd.IP()))
    loss = re.search(r"([\d.]+)% packet loss", out)
    rtt = re.search(r"= [\d.]+/([\d.]+)/", out)
    pdr = 100.0 - float(loss.group(1)) if loss else 0.0
    delay = float(rtt.group(1)) / 2.0 if rtt else float("nan")
    hd.cmd("iperf -u -s -p 5002 > /tmp/iperf_srv.txt 2>&1 &")
    time.sleep(0.5)
    res = hs.cmd("iperf -u -c %s -p 5002 -b 20M -t 3 -y C" % hd.IP())
    hd.cmd("pkill -f 'iperf -u -s -p 5002'")
    try:
        thr = float(res.strip().splitlines()[-1].split(",")[-1]) / 1e6
    except Exception:
        thr = 0.0
    return pdr, delay, thr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", default="results/topology.json")
    ap.add_argument("--scenario", choices=["normal", "blackhole", "dos"], default="normal")
    ap.add_argument("--label", default="rl")
    ap.add_argument("--flows", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/mininet_%s_%s.csv")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    import json
    topo = json.load(open(a.topology))
    g = nx.Graph([(l["u"], l["v"]) for l in topo["links"]])
    by_deg = sorted(g.nodes, key=lambda n: -g.degree[n])
    bad, attackers = set(), []
    if a.scenario == "blackhole":
        bad = set(rng.sample(by_deg[:6], 2))
    elif a.scenario == "dos":
        bad = {rng.choice(by_deg[:6])}
    pairs, _ = benign_pairs(a.topology, bad, a.flows, rng)
    if a.scenario == "dos":
        attackers = [n for n in rng.sample([x for x in g if x not in bad], 3)]

    net, _, _ = build_net(a.topology)
    time.sleep(5)                                   # LLDP discovery
    net.pingAll(timeout=1)                          # populate nothing but warm up ARP / flows
    if a.scenario == "blackhole":
        for b in bad:
            start_blackhole(net, b)
    if a.scenario == "dos":
        start_dos(net, attackers, next(iter(bad)), duration=a.flows * 10)
    time.sleep(6)                                   # let telemetry see the attack

    rows = []
    for i, (s, d) in enumerate(pairs):
        pdr, delay, thr = measure(net, s, d)
        rows.append(dict(flow=i, src=s, dst=d, pdr_pct=pdr, delay_ms=delay, throughput_mbps=thr,
                         scenario=a.scenario, label=a.label, compromised=sorted(bad)))
        print(rows[-1], flush=True)
    if a.scenario == "blackhole":
        for b in bad:
            stop_blackhole(net, b)
    if a.scenario == "dos":
        stop_dos(net, attackers, next(iter(bad)))
    net.stop()
    path = a.out % (a.scenario, a.label)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("wrote", path)


if __name__ == "__main__":
    main()
