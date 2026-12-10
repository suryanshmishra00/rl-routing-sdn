"""Mininet emulation of the 20-node scale-free SDN used in training (Sec. III-A).

    sudo python3 deployment/mininet_topology.py --topology results/topology.json      # interactive CLI

Conventions (shared with ryu_rl_router.py):
    switch s<k> (dpid k+1) <-> node k ; host h<k>: 10.0.0.<k+1>, MAC 00:00:00:00:00:<k+1>
    the host link is added FIRST, so every host is on port 1 of its switch.
"""
import argparse
import json


def build_net(topology_json, controller_ip="127.0.0.1", controller_port=6633):
    from mininet.link import TCLink
    from mininet.net import Mininet
    from mininet.node import OVSSwitch, RemoteController

    with open(topology_json) as f:
        topo = json.load(f)
    net = Mininet(controller=None, switch=OVSSwitch, link=TCLink, autoSetMacs=False, build=False)
    net.addController("c0", controller=RemoteController, ip=controller_ip, port=controller_port)
    sw, hosts = {}, {}
    for k in topo["nodes"]:
        sw[k] = net.addSwitch("s%d" % k, dpid="%016x" % (k + 1), protocols="OpenFlow13")
        hosts[k] = net.addHost("h%d" % k, ip="10.0.0.%d/24" % (k + 1), mac="00:00:00:00:00:%02x" % (k + 1))
    for k in topo["nodes"]:                          # host links first -> host port = 1
        net.addLink(hosts[k], sw[k], bw=1000)
    for l in topo["links"]:
        net.addLink(sw[l["u"]], sw[l["v"]], bw=l["capacity_mbps"], delay="%.2fms" % l["delay_ms"])
    net.build()
    net.start()
    return net, sw, hosts


# ---------------------------------------------------------------- attacks
def start_blackhole(net, node, host_port=1):
    """Drop every packet entering switch `node` from another switch (transit traffic).
    Priority 1000 beats the controller's priority-100 forwarding rules."""
    s = net.get("s%d" % node)
    for intf in s.intfList():
        port = s.ports[intf]
        if intf.name != "lo" and port != host_port:
            s.cmd("ovs-ofctl -O OpenFlow13 add-flow %s 'priority=1000,in_port=%d,actions=drop'" % (s.name, port))


def stop_blackhole(net, node):
    s = net.get("s%d" % node)
    s.cmd("ovs-ofctl -O OpenFlow13 --strict del-flows %s 'priority=1000'" % s.name)


def start_dos(net, attackers, victim, rate_mbps=90, duration=60):
    """UDP flood from several compromised hosts towards the victim's host (needs iperf)."""
    v = net.get("h%d" % victim)
    v.cmd("iperf -u -s -p 5001 > /dev/null 2>&1 &")
    for a in attackers:
        net.get("h%d" % a).cmd("iperf -u -c %s -p 5001 -b %dM -t %d > /dev/null 2>&1 &"
                               % (v.IP(), rate_mbps, duration))


def stop_dos(net, attackers, victim):
    for a in attackers:
        net.get("h%d" % a).cmd("pkill -f 'iperf -u -c'")
    net.get("h%d" % victim).cmd("pkill -f 'iperf -u -s'")


if __name__ == "__main__":
    from mininet.cli import CLI
    from mininet.log import setLogLevel
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", default="results/topology.json")
    ap.add_argument("--controller-ip", default="127.0.0.1")
    a = ap.parse_args()
    setLogLevel("info")
    net, _, _ = build_net(a.topology, a.controller_ip)
    CLI(net)
    net.stop()
