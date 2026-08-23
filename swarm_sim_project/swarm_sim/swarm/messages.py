from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple, List


@dataclass
class SwarmMessage:
    msg_type: str = "MSG"
    src: str = ""
    time: float = 0.0
    seq: int = 0

    def size_bytes(self) -> int:
        return 32


@dataclass
class HeartbeatMessage(SwarmMessage):
    msg_type: str = "HEARTBEAT"
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw: float = 0.0
    battery: float = 100.0
    task: str = ""
    state: str = ""
    health: str = "OK"

    def size_bytes(self) -> int:
        return 96


@dataclass
class MineMessage(SwarmMessage):
    msg_type: str = "MINE"
    mine_id: str = ""
    x: float = 0.0
    y: float = 0.0
    radius: float = 0.1
    confidence: float = 0.5
    classification: str = "MINE"
    buried: bool = False
    first_source: str = ""

    def size_bytes(self) -> int:
        return 96


@dataclass
class ObstacleMessage(SwarmMessage):
    msg_type: str = "OBSTACLE"
    x: float = 0.0
    y: float = 0.0
    radius: float = 0.2

    def size_bytes(self) -> int:
        return 48


@dataclass
class ExploredMessage(SwarmMessage):
    msg_type: str = "EXPLORED"
    x: float = 0.0
    y: float = 0.0
    radius: float = 1.0

    def size_bytes(self) -> int:
        return 48


@dataclass
class PathMessage(SwarmMessage):
    msg_type: str = "PATH"
    path_version: int = 0
    points: List[Tuple[float, float, float]] = field(default_factory=list)

    def size_bytes(self) -> int:
        return 32 + 24 * len(self.points)


class MessageFilter:
    """Rejects stale and duplicate/out-of-order messages."""

    def __init__(self, max_stale_s: float):
        self.max_stale_s = float(max_stale_s)
        self.last_seq = {}

    def accept(self, msg: SwarmMessage, now: float) -> bool:
        if now - msg.time > self.max_stale_s:
            return False

        key = msg.src
        last = self.last_seq.get(key, -1)
        if msg.seq <= last:
            return False

        self.last_seq[key] = msg.seq
        return True