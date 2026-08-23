from __future__ import annotations

import numpy as np

from swarm_sim.mission.fsm import MissionState, MissionFSM


class MissionManager:
    """
    Per-drone autonomous mission FSM.
    No ground-station commands are accepted.
    """

    def __init__(self, drone_id: str, index: int, cfg: dict):
        self.id = drone_id
        self.index = index
        self.cfg = cfg
        self.fsm = MissionFSM()
        self.enter_time = 0.0

        self.mode = "hold"
        self.task = "boot"
        self.prev_state = MissionState.BOOT

        self.last_sync = -1e9
        self.last_map = -1e9
        self.last_mine_event = -1e9

        self.path_version_seen = 0
        self.safe_path_requested = False

    def _set_state(self, state: MissionState, t: float):
        if state != self.fsm.state:
            self.fsm.transition(state, t)
            self.enter_time = float(t)

    def update(
        self,
        t: float,
        est_state,
        fused_map,
        allocator,
        battery_pct: float,
        rc_kill: bool,
        human_seen: bool,
        formation_error: float,
        explored_pct: float,
        new_mines: int,
        path_version: int,
    ):
        cfg_m = self.cfg["mission"]
        cfg_f = self.cfg["formation"]

        state = self.fsm.state
        dt_state = t - self.enter_time

        # Emergency termination has highest priority.
        if rc_kill:
            self._set_state(MissionState.EMERGENCY_TERMINATION, t)
            self.mode = "terminate"
            self.task = "emergency_termination"
            return

        # Battery failsafe.
        if battery_pct < float(cfg_m["land_battery_pct"]) and state not in {
            MissionState.LANDING,
            MissionState.DISARM,
            MissionState.FAILSAFE,
            MissionState.EMERGENCY_TERMINATION,
        }:
            self._set_state(MissionState.FAILSAFE, t)
            self.mode = "land"
            self.task = "battery_failsafe_land"
            return

        if state == MissionState.BOOT:
            self.mode = "hold"
            self.task = "boot"
            if dt_state > 0.5:
                self._set_state(MissionState.SELF_TEST, t)

        elif state == MissionState.SELF_TEST:
            self.mode = "hold"
            self.task = "self_test"
            if dt_state > 1.0:
                self._set_state(MissionState.ARM_CHECK, t)

        elif state == MissionState.ARM_CHECK:
            self.mode = "hold"
            self.task = "arm_check"
            if battery_pct > 20.0:
                self._set_state(MissionState.TAKEOFF, t)

        elif state == MissionState.TAKEOFF:
            self.mode = "takeoff"
            self.task = "takeoff_to_formation_altitude"
            if est_state.pos[2] >= 0.95 * float(cfg_f["altitude_m"]):
                self._set_state(MissionState.FORMATION, t)

        elif state == MissionState.FORMATION:
            self.mode = "formation"
            self.task = "maintain_formation_at_20ft"
            if dt_state >= float(cfg_f["hold_s"]) and formation_error < 2.0:
                self._set_state(MissionState.SCOUTING, t)

        elif state == MissionState.SCOUTING:
            self.mode = "survey"
            self.task = f"survey_sector_{self.index + 1}"

            if new_mines > 0 and t - self.last_mine_event > 5.0:
                self.prev_state = MissionState.SCOUTING
                self._set_state(MissionState.MINE_DETECTION, t)
                self.last_mine_event = t
            elif t - self.last_sync > float(cfg_m["sync_interval_s"]):
                self.prev_state = MissionState.SCOUTING
                self._set_state(MissionState.SWARM_SYNC, t)
                self.last_sync = t
            elif t - self.last_map > float(cfg_m["map_interval_s"]):
                self.prev_state = MissionState.SCOUTING
                self._set_state(MissionState.MAP_UPDATE, t)
                self.last_map = t
            elif dt_state >= float(cfg_m["scout_duration_s"]) or explored_pct >= 0.85:
                self._set_state(MissionState.SAFE_PATH_GENERATION, t)

        elif state == MissionState.MINE_DETECTION:
            self.mode = "avoid"
            self.task = "register_and_avoid_mine"
            if dt_state > 1.0:
                if path_version > 0:
                    self._set_state(MissionState.DYNAMIC_REPLANNING, t)
                else:
                    self._set_state(MissionState.SCOUTING, t)

        elif state == MissionState.MAP_UPDATE:
            self.mode = "map"
            self.task = "update_local_and_fused_map"
            if dt_state > 0.3:
                self._set_state(self.prev_state, t)

        elif state == MissionState.SWARM_SYNC:
            self.mode = "sync"
            self.task = "swarm_sync"
            if dt_state > 0.5:
                self._set_state(self.prev_state, t)

        elif state == MissionState.SAFE_PATH_GENERATION:
            self.mode = "hold"
            self.task = "generate_safe_path"
            self.safe_path_requested = True

            if path_version > self.path_version_seen:
                self.path_version_seen = path_version
                self._set_state(MissionState.PATH_MARKING, t)
            elif dt_state > 10.0:
                self._set_state(MissionState.FAILSAFE, t)

        elif state == MissionState.PATH_MARKING:
            self.mode = "path_follow"
            self.task = "mark_and_follow_safe_path"
            if dt_state > 2.0:
                if human_seen:
                    self._set_state(MissionState.HUMAN_TRACKING, t)
                else:
                    self._set_state(MissionState.MISSION_COMPLETE, t)

        elif state == MissionState.HUMAN_TRACKING:
            self.mode = "human_follow"
            self.task = "track_human"
            if dt_state > float(cfg_m["human_track_s"]):
                self._set_state(MissionState.MISSION_COMPLETE, t)

        elif state == MissionState.DYNAMIC_REPLANNING:
            self.mode = "hold"
            self.task = "dynamic_replan"
            self.safe_path_requested = True

            if path_version > self.path_version_seen:
                self.path_version_seen = path_version
                self._set_state(MissionState.PATH_MARKING, t)
            elif dt_state > 8.0:
                self._set_state(MissionState.FAILSAFE, t)

        elif state == MissionState.MISSION_COMPLETE:
            self.mode = "path_follow" if path_version > 0 else "hold"
            self.task = "mission_complete"
            if dt_state > 8.0:
                self._set_state(MissionState.LANDING, t)

        elif state == MissionState.LANDING:
            self.mode = "land"
            self.task = "autonomous_landing"
            if est_state.pos[2] < 0.15:
                self._set_state(MissionState.DISARM, t)

        elif state == MissionState.DISARM:
            self.mode = "disarm"
            self.task = "disarmed"

        elif state == MissionState.FAILSAFE:
            self.mode = "land"
            self.task = "failsafe_landing"
            if est_state.pos[2] < 0.15:
                self._set_state(MissionState.DISARM, t)

        elif state == MissionState.EMERGENCY_TERMINATION:
            self.mode = "terminate"
            self.task = "emergency_termination"