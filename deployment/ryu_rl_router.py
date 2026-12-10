"""Ryu application: RL-based secure adaptive routing  (Sec. III-E, 'Real-Time Integration').

Run (Ryu 4.34 / Python 3.8-3.9):
    cd rl_sdn_routing
    PYTHONPATH=. RL_MODEL=results/dqn_model.npz RL_TOPOLOGY=results/topology.json \
        ryu-manager --observe-links deployment/ryu_rl_router.py

Environment variables
    RL_MODE       rl (default) | sp   -- 'sp' = static shortest-path baseline for A/B runs
    RL_MODEL      path to the trained .npz Q-network
    RL_TOPOLOGY   path to topology.json exported by training
    RL_POLL_S     telemetry polling interval in seconds (default 2)

What it does
  1. Discovers inter-switch ports via LLDP (--observe-links).
  2. Polls OpenFlow port statistics -> link utilisation and a per-switch anomaly
     score (rx/tx packet imbalance => blackhole, saturated links => flooding).
  3. On a table-miss IPv4 packet-in, asks PathPlanner (the trained DQN) for the
     route, installs the flow entries along it, and forwards the packet.
  4. Answers ARP itself (proxy ARP), so no broadcast storms in the looped topology.

Conventions shared with deployment/mininet_topology.py
    switch s<k> has dpid k+1  <->  node id k;  host h<k> = 10.0.0.<k+1>, MAC 00:..:<k+1>,
    attached to switch k on port 1.

NOTE: this file needs Ryu + Open vSwitch + Mininet, which are not part of the
Python test environment; it is a thin OpenFlow shell around PathPlanner (which
IS unit-tested).  See README, section 'Deployment on Mininet + Ryu'.
"""
import json
import os
import time

import numpy as np
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.lib import hub
from ryu.lib.packet import arp, ethernet, ether_types, ipv4, packet
from ryu.ofproto import ofproto_v1_3
from ryu.topology import event
from ryu.topology.api import get_link

from sdn_rl.controller_logic import PathPlanner

HOST_PORT = 1
FLOW_PRIORITY = 100
FLOW_IDLE_TIMEOUT = 30


def ip_of(node):  return "10.0.0.%d" % (node + 1)
def mac_of(node): return "00:00:00:00:00:%02x" % (node + 1)
def node_of_ip(ip): return int(ip.split(".")[-1]) - 1


class RLSecureRouter(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mode = os.environ.get("RL_MODE", "rl")
        self.poll_s = float(os.environ.get("RL_POLL_S", "2"))
        self.planner = PathPlanner(os.environ.get("RL_TOPOLOGY", "results/topology.json"),
                                   os.environ.get("RL_MODEL", "results/dqn_model.npz"), mode=mode)
        self.n = self.planner.n
        self.datapaths = {}                 # dpid -> datapath
        self.port_to_nbr = {}               # (dpid, port) -> neighbour node
        self.nbr_port = {}                  # (dpid, neighbour node) -> port
        self.prev = {}                      # dpid -> {port: (rx_bytes, tx_bytes, rx_pkts, tx_pkts)}
        self.prev_t = {}
        self.tx_rate = {}                   # (dpid, port) -> Mbps
        self.drop_ewma = np.zeros(self.n)   # per-switch rx/tx imbalance (blackhole indicator)
        self.link_util = {}                 # (u, v) -> utilisation
        self.ids_scores = np.full(self.n, 0.1, dtype=np.float32)
        self.logf = open(os.environ.get("RL_DECISION_LOG", "rl_decisions.jsonl"), "a")
        hub.spawn(self._poll_loop)
        self.logger.info("RLSecureRouter started in mode=%s with %d switches", mode, self.n)

    # ---------------------------------------------------------- discovery
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def _features(self, ev):
        dp = ev.msg.datapath
        parser, ofp = dp.ofproto_parser, dp.ofproto
        self.datapaths[dp.id] = dp
        match = parser.OFPMatch()           # table-miss -> controller
        actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)]
        self._add_flow(dp, 0, match, actions)

    @set_ev_cls([event.EventLinkAdd, event.EventLinkDelete])
    def _links_changed(self, ev):
        self.port_to_nbr.clear(); self.nbr_port.clear()
        for l in get_link(self, None):
            u, v = l.src.dpid - 1, l.dst.dpid - 1
            self.port_to_nbr[(l.src.dpid, l.src.port_no)] = v
            self.nbr_port[(l.src.dpid, v)] = l.src.port_no

    # ---------------------------------------------------------- telemetry
    def _poll_loop(self):
        while True:
            for dp in list(self.datapaths.values()):
                dp.send_msg(dp.ofproto_parser.OFPPortStatsRequest(dp, 0, dp.ofproto.OFPP_ANY))
            hub.sleep(self.poll_s)

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def _port_stats(self, ev):
        dpid, now = ev.msg.datapath.id, time.time()
        cur, rx_p, tx_p = {}, 0, 0
        for st in ev.msg.body:
            if st.port_no >= 0xffffff00:    # skip OFPP_LOCAL etc.
                continue
            cur[st.port_no] = (st.rx_bytes, st.tx_bytes, st.rx_packets, st.tx_packets)
        if dpid in self.prev:
            dt = max(now - self.prev_t[dpid], 1e-3)
            for port, (rb, tb, rp, tp) in cur.items():
                if port in self.prev[dpid]:
                    prb, ptb, prp, ptp = self.prev[dpid][port]
                    self.tx_rate[(dpid, port)] = 8e-6 * (tb - ptb) / dt
                    rx_p += rp - prp; tx_p += tp - ptp
            node = dpid - 1
            ratio = max(0.0, (rx_p - tx_p) / rx_p) if rx_p >= 20 else 0.0     # packets in but not out
            self.drop_ewma[node] = 0.5 * self.drop_ewma[node] + 0.5 * ratio
            self._refresh_scores()
        self.prev[dpid], self.prev_t[dpid] = cur, now

    def _refresh_scores(self):
        util = {}
        for (u, v), cap in self.planner.capacity.items():
            r1 = self.tx_rate.get((u + 1, self.nbr_port.get((u + 1, v), -1)), 0.0)
            r2 = self.tx_rate.get((v + 1, self.nbr_port.get((v + 1, u), -1)), 0.0)
            util[(u, v)] = max(r1, r2) / cap
        self.link_util = util
        node_util = np.zeros(self.n)
        for (u, v), x in util.items():
            node_util[u] = max(node_util[u], x); node_util[v] = max(node_util[v], x)
        flood = np.clip((node_util - 0.9) / 0.5, 0, 1) * 0.8      # saturated links -> DoS suspicion
        drop = np.clip(0.1 + 0.9 * self.drop_ewma, 0, 1)         # rx>>tx -> blackhole suspicion
        self.ids_scores = np.maximum(drop, flood).astype(np.float32)

    # ------------------------------------------------------------ routing
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in(self, ev):
        msg, dp = ev.msg, ev.msg.datapath
        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocols(ethernet.ethernet)[0]
        if eth.ethertype == ether_types.ETH_TYPE_ARP:
            return self._proxy_arp(dp, msg.match["in_port"], pkt.get_protocol(arp.arp))
        ip = pkt.get_protocol(ipv4.ipv4)
        if eth.ethertype != ether_types.ETH_TYPE_IP or ip is None:
            return
        src, dst = node_of_ip(ip.src), node_of_ip(ip.dst)
        path, info = self.planner.plan(src, dst, self.ids_scores, self.link_util)
        self._install_path(path, ip.src, ip.dst)
        self.logf.write(json.dumps({"t": time.time(), "src": src, "dst": dst, "path": path,
                                    "ids": [round(float(x), 2) for x in self.ids_scores], **info}) + "\n")
        self.logf.flush()
        self._forward(dp, msg, path)

    def _install_path(self, path, ip_src, ip_dst):
        for i, node in enumerate(path):
            dpid = node + 1
            dp = self.datapaths.get(dpid)
            if dp is None:
                continue
            out = HOST_PORT if i == len(path) - 1 else self.nbr_port.get((dpid, path[i + 1]))
            if out is None:
                continue
            parser = dp.ofproto_parser
            match = parser.OFPMatch(eth_type=0x0800, ipv4_src=ip_src, ipv4_dst=ip_dst)
            self._add_flow(dp, FLOW_PRIORITY, match, [parser.OFPActionOutput(out)], idle=FLOW_IDLE_TIMEOUT)

    def _forward(self, dp, msg, path):
        dpid = dp.id
        i = path.index(dpid - 1) if (dpid - 1) in path else 0
        out = HOST_PORT if i == len(path) - 1 else self.nbr_port.get((dpid, path[i + 1]))
        if out is None:
            return
        parser, ofp = dp.ofproto_parser, dp.ofproto
        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        dp.send_msg(parser.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id, in_port=msg.match["in_port"],
                                        actions=[parser.OFPActionOutput(out)], data=data))

    def _proxy_arp(self, dp, in_port, a):
        if a is None or a.opcode != arp.ARP_REQUEST:
            return
        target = node_of_ip(a.dst_ip)
        if not 0 <= target < self.n:
            return
        parser, ofp = dp.ofproto_parser, dp.ofproto
        p = packet.Packet()
        p.add_protocol(ethernet.ethernet(ethertype=ether_types.ETH_TYPE_ARP, dst=a.src_mac, src=mac_of(target)))
        p.add_protocol(arp.arp(opcode=arp.ARP_REPLY, src_mac=mac_of(target), src_ip=a.dst_ip,
                               dst_mac=a.src_mac, dst_ip=a.src_ip))
        p.serialize()
        dp.send_msg(parser.OFPPacketOut(datapath=dp, buffer_id=ofp.OFP_NO_BUFFER, in_port=ofp.OFPP_CONTROLLER,
                                        actions=[parser.OFPActionOutput(in_port)], data=p.data))

    def _add_flow(self, dp, priority, match, actions, idle=0):
        parser, ofp = dp.ofproto_parser, dp.ofproto
        inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
        dp.send_msg(parser.OFPFlowMod(datapath=dp, priority=priority, match=match, instructions=inst,
                                      idle_timeout=idle))
