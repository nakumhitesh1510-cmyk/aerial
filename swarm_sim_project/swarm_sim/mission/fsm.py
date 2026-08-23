from __future__ import annotations

from enum import Enum, auto
from typing import List, Tuple


class MissionState(Enum):
    BOOT = auto()
    SELF_TEST = auto()
    ARM_CHECK = auto()
    TAKEOFF = auto()
    FORMATION = auto()
    SCOUTING = auto()
    MINE_DETECTION = auto()
    MAP_UPDATE = auto()
    SWARM_SYNC = auto()
    SAFE_PATH_GENERATION = auto()
    PATH_MARKING = auto()
    HUMAN_TRACKING = auto()
    DYNAMIC_REPLANNING = auto()
    MISSION_COMPLETE = auto()
    LANDING = auto()
    DISARM = auto()
    FAILSAFE = auto()
    EMERGENCY_TERMINATION = auto()


class MissionFSM:
    def __init__(self):
        self.state = MissionState.BOOT
        self.history: List[Tuple[float, MissionState]] = []

    def transition(self, new_state: MissionState, t: float):
        if new_state != self.state:
            self.state = new_state
            self.history.append((float(t), new_state))