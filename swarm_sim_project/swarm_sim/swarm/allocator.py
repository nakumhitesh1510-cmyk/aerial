from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np


class DistributedTaskAllocator:
    """
    Distributed area partitioning and formation-slot allocation.
    Uses only peer heartbeats; no central controller.
    """

    def __init__(self, drone_id: str, index: int, cfg: dict):
        self.id = drone_id
        self.index = index
        self.cfg = cfg
        self.peers: Dict[str, object] = {}

    def update_from_heartbeat(self, msg):
        self.peers[msg.src] = msg

    def active_ids(self, t: float) -> List[str]:
        timeout = float(self.cfg["comms"].get("timeout_s", 2.0))
        ids = [self.id]

        for src, hb in self.peers.items():
            if t - hb.time <= timeout:
                ids.append(src)

        return sorted(set(ids))

    def peer_positions(self, t: float) -> Dict[str, np.ndarray]:
        timeout = float(self.cfg["comms"].get("timeout_s", 2.0))
        out = {}
        for src, hb in self.peers.items():
            if t - hb.time <= timeout:
                out[src] = np.array(hb.pos, dtype=float)
        return out

    def assigned_sector(self, t: float) -> Tuple[float, float]:
        active = self.active_ids(t)
        if self.id not in active:
            active.append(self.id)
            active = sorted(active)

        start = float(self.cfg["field"]["start_zone_length_m"])
        end = float(self.cfg["field"]["length_m"]) - float(self.cfg["field"]["exit_zone_length_m"])
        idx = active.index(self.id)
        span = (end - start) / float(len(active))

        return start + idx * span, start + (idx + 1) * span

    def formation_slot_offset(self, t: float) -> Tuple[float, float]:
        active = self.active_ids(t)
        idx = active.index(self.id) if self.id in active else 0
        sep = float(self.cfg["formation"].get("separation_m", 2.5))

        if len(active) == 1:
            return (0.0, 0.0)
        if len(active) == 2:
            return (-sep, 0.0) if idx == 0 else (sep, 0.0)

        # Triangle formation for 3 drones.
        offsets = [
            (-sep, -sep * 0.7),
            (sep, -sep * 0.7),
            (0.0, sep),
        ]
        return offsets[idx % 3]

    def formation_target(self, t: float, est_pos: np.ndarray) -> np.ndarray:
        active = self.active_ids(t)
        peers = self.peer_positions(t)

        points = [np.asarray(est_pos[:2], dtype=float)]
        for aid in active:
            if aid != self.id and aid in peers:
                points.append(peers[aid][:2])

        centroid = np.mean(np.vstack(points), axis=0)
        off = self.formation_slot_offset(t)
        alt = float(self.cfg["formation"]["altitude_m"])

        return np.array([centroid[0] + off[0], centroid[1] + off[1], alt], dtype=float)

    def survey_waypoints(self, t: float, spacing: float = 3.0) -> List[Tuple[float, float, float]]:
        x_min, x_max = self.assigned_sector(t)
        width = float(self.cfg["field"]["width_m"])
        alt = float(self.cfg["formation"]["altitude_m"])

        ys = np.arange(1.5, width - 1.0, spacing)
        xs = np.arange(x_min + 2.0, max(x_min + 2.1, x_max - 1.0), spacing)

        pts = []
        for i, x in enumerate(xs):
            if i % 2 == 0:
                for y in ys:
                    pts.append((float(x), float(y), alt))
            else:
                for y in reversed(ys):
                    pts.append((float(x), float(y), alt))

        return pts