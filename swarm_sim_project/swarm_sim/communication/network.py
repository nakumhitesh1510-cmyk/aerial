from __future__ import annotations

import heapq
from typing import Dict, List
import numpy as np

from swarm_sim.swarm.messages import SwarmMessage


class SimulatedWirelessNetwork:
    """
    Drone-to-drone broadcast network with:
      - packet loss
      - latency
      - jitter
      - bandwidth limit
      - dropout
      - stale delivery
      - stats
    """

    def __init__(self, cfg: dict, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.registered: List[str] = []

        self.heap = []
        self.seq = 0

        self.stats = {
            "sent": 0,
            "delivered": 0,
            "dropped_loss": 0,
            "dropped_bandwidth": 0,
            "dropped_dropout": 0,
        }

        self.latencies: List[float] = []
        self.bytes_in_window = 0
        self.window_start = 0.0
        self.bandwidth_bytes_per_s = float(cfg["comms"]["bandwidth_kbps"]) * 1000.0 / 8.0
        self.dropout_until = -1.0

    def register(self, drone_id: str):
        if drone_id not in self.registered:
            self.registered.append(drone_id)

    def recent_quality(self) -> float:
        total = self.stats["sent"]
        if total <= 0:
            return 1.0
        return float(np.clip(self.stats["delivered"] / float(total), 0.0, 1.0))

    def broadcast(self, src: str, msg: SwarmMessage, t: float):
        if src not in self.registered:
            return

        # Random dropout window
        if t < self.dropout_until:
            self.stats["dropped_dropout"] += 1
            return

        # Packet loss
        if self.rng.random() < float(self.cfg["comms"]["packet_loss"]):
            self.stats["dropped_loss"] += 1
            return

        # Bandwidth accounting over 1-second window
        if t - self.window_start >= 1.0:
            self.window_start = t
            self.bytes_in_window = 0

        size = msg.size_bytes()
        if self.bytes_in_window + size > self.bandwidth_bytes_per_s:
            self.stats["dropped_bandwidth"] += 1
            return

        self.bytes_in_window += size

        self.seq += 1
        msg.seq = self.seq
        msg.src = src
        msg.time = float(t)

        latency_ms = float(self.cfg["comms"]["latency_ms_mean"])
        jitter_ms = float(self.cfg["comms"]["latency_ms_jitter"])
        latency = max(0.0, latency_ms + self.rng.normal(0.0, jitter_ms)) / 1000.0

        delivery_time = t + latency
        heapq.heappush(self.heap, (delivery_time, self.seq, src, msg))
        self.stats["sent"] += 1

    def update(self, t: float) -> Dict[str, List[SwarmMessage]]:
        # Occasionally start a dropout window.
        p_drop = float(self.cfg["comms"].get("dropout_probability_per_step", 0.0005))
        if self.rng.random() < p_drop:
            self.dropout_until = t + float(self.rng.uniform(1.0, 5.0))

        deliveries: Dict[str, List[SwarmMessage]] = {drone: [] for drone in self.registered}

        while self.heap and self.heap[0][0] <= t:
            delivery_time, _, src, msg = heapq.heappop(self.heap)

            # Messages become stale while in queue.
            if t - msg.time > float(self.cfg["comms"]["max_stale_s"]):
                continue

            for drone_id in self.registered:
                if drone_id == src:
                    continue
                deliveries[drone_id].append(msg)

            self.stats["delivered"] += 1
            self.latencies.append(float(delivery_time - msg.time))
            if len(self.latencies) > 1000:
                self.latencies.pop(0)

        return deliveries