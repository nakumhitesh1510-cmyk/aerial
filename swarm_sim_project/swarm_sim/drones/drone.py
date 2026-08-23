from __future__ import annotations

from typing import List, Optional
import numpy as np

from swarm_sim.utils.math_utils import RateLimiter, clamp, norm2, wrap_angle
from swarm_sim.sensors.suite import SensorSuite
from swarm_sim.perception.detector import PerceptionPipeline
from swarm_sim.localization.ekf import ComplementaryEstimator
from swarm_sim.mapping.maps import FusedMap
from swarm_sim.swarm.allocator import DistributedTaskAllocator
from swarm_sim.swarm.messages import (
    HeartbeatMessage,
    MineMessage,
    ObstacleMessage,
    ExploredMessage,
    PathMessage,
    MessageFilter,
)
from swarm_sim.mission.manager import MissionManager
from swarm_sim.drones.computer import CompanionComputer, BatteryModel
from swarm_sim.physics.dynamics import ControlCommand
from swarm_sim.planning.planner import plan_safe_path


class Drone:
    """
    A single autonomous drone.
    This object contains only onboard software state.
    It must not use ground truth directly for navigation.
    """

    def __init__(
        self,
        drone_id: str,
        index: int,
        cfg: dict,
        hardware,
        init_pos: np.ndarray,
        init_yaw: float,
        seed: int = 1,
    ):
        self.id = drone_id
        self.index = index
        self.cfg = cfg
        self.hardware = hardware
        self.rng = np.random.default_rng(seed)

        self.estimator = ComplementaryEstimator(cfg)
        self.estimator.initialize(init_pos, init_yaw)

        self.sensors = SensorSuite(cfg, seed=seed + 100)
        self.perception = PerceptionPipeline(cfg)
        self.fused_map = FusedMap(cfg)
        self.allocator = DistributedTaskAllocator(drone_id, index, cfg)
        self.mission = MissionManager(drone_id, index, cfg)

        self.computer = CompanionComputer(cfg)
        self.battery = BatteryModel(voltage=14.8, capacity_mah=1800.0)

        self.tx_limiter = RateLimiter(cfg["rates"]["comms_hz"])
        self.map_limiter = RateLimiter(cfg["rates"]["mapping_hz"])
        self.msg_filter = MessageFilter(float(cfg["comms"]["max_stale_s"]))

        self.last_perception = []
        self.last_human = None
        self.last_human_time = -1e9

        self.survey_waypoints: List = []
        self.survey_index = 0
        self.current_sector = None
        self.current_waypoint = None

        self.path: List = []
        self.path_version = 0
        self.path_index = 0
        self.last_sent_path_version = 0

        self.traj_est: List = []
        self.telemetry = {}

        self.formation_error = 999.0
        self.link_quality = 1.0
        self.rc_kill = False

        self.min_mine_clearance = 999.0

    # -----------------------
    # Communication RX
    # -----------------------
    def process_delivered(self, messages, sim_time: float):
        for msg in messages:
            if not self.msg_filter.accept(msg, sim_time):
                continue

            mtype = msg.msg_type

            if mtype == "HEARTBEAT":
                self.allocator.update_from_heartbeat(msg)

            elif mtype == "MINE":
                self.fused_map.add_mine(
                    x=msg.x,
                    y=msg.y,
                    radius=msg.radius,
                    confidence=msg.confidence,
                    classification=msg.classification,
                    src=msg.src,
                    timestamp=msg.time,
                    buried=msg.buried,
                )

            elif mtype == "OBSTACLE":
                self.fused_map.add_obstacle(
                    x=msg.x,
                    y=msg.y,
                    radius=msg.radius,
                    src=msg.src,
                    timestamp=msg.time,
                )

            elif mtype == "EXPLORED":
                self.fused_map.add_explored(
                    x=msg.x,
                    y=msg.y,
                    radius=msg.radius,
                    src=msg.src,
                    timestamp=msg.time,
                )

            elif mtype == "PATH":
                # Accept first/updated swarm path candidate.
                if msg.path_version > self.path_version:
                    self.path = list(msg.points)
                    self.path_version = int(msg.path_version)
                    self.path_index = 0

    # -----------------------
    # Main update
    # -----------------------
    def update(
        self,
        sim_time: float,
        dt: float,
        truth,
        world,
        network,
    ) -> ControlCommand:
        # 1. Sensors
        sample = self.sensors.measure(sim_time, truth, world)

        # 2. State estimation
        self.estimator.update(sample, dt)
        est = self.estimator.get_state()

        # 3. Perception
        perceived = self.perception.process(sample, est)
        if perceived is not None:
            self.last_perception = perceived
            for obj in perceived:
                if obj.kind == "human":
                    self.last_human = obj
                    self.last_human_time = sim_time

        # 4. Mapping
        new_mines = 0
        if self.map_limiter.tick(sim_time):
            new_mines = self._update_map(est, sim_time)

        # 5. Formation error
        self._update_formation_error(est, sim_time)

        # 6. Mission FSM
        human_seen = (sim_time - self.last_human_time) < 5.0
        explored_pct = self.fused_map.explored_fraction()

        self.mission.update(
            t=sim_time,
            est_state=est,
            fused_map=self.fused_map,
            allocator=self.allocator,
            battery_pct=self.battery.percent(),
            rc_kill=self.rc_kill,
            human_seen=human_seen,
            formation_error=self.formation_error,
            explored_pct=explored_pct,
            new_mines=new_mines,
            path_version=self.path_version,
        )

        # 7. Safe path generation request
        if self.mission.safe_path_requested:
            self._generate_safe_path(est)

        # 8. Survey waypoint management
        self._update_survey(sim_time, est)

        # 9. Control law
        cmd = self._compute_control(sim_time, dt, est)

        # 10. Communication TX
        if self.tx_limiter.tick(sim_time):
            self._send_messages(sim_time, est, network)

        # 11. Compute/power/battery/thermal
        workload = self._compute_workload(sample, perceived is not None)
        power = self._estimate_power(est, cmd, workload)
        self.computer.update(dt, workload, power)
        self.battery.discharge(power, dt)

        # 12. Telemetry and trajectory
        if not self.traj_est or sim_time - self.traj_est[-1][0] > 0.2:
            self.traj_est.append((sim_time, float(est.pos[0]), float(est.pos[1])))
            if len(self.traj_est) > 1000:
                self.traj_est.pop(0)

        self._update_telemetry(sim_time, est, explored_pct, network)

        return cmd

    # -----------------------
    # Mapping
    # -----------------------
    def _camera_footprint_radius(self, z: float) -> float:
        fov = np.deg2rad(float(self.cfg["camera"]["fov_deg"]))
        return float(max(1.0, z * np.tan(fov / 2.0)))

    def _update_map(self, est, sim_time: float) -> int:
        footprint = self._camera_footprint_radius(est.pos[2])
        self.fused_map.add_explored(est.pos[0], est.pos[1], footprint, self.id, sim_time)

        new_mines = 0

        for obj in self.last_perception:
            if obj.kind in {"mine_surface", "mine_buried_cue", "mine_like_false_positive"}:
                if obj.kind == "mine_like_false_positive" and obj.confidence < 0.70:
                    continue

                classification = "MINE" if obj.kind != "mine_like_false_positive" else "MINE_SUSPECT"
                buried = obj.kind == "mine_buried_cue"

                is_new, uid, mine, updated = self.fused_map.add_mine(
                    x=obj.x,
                    y=obj.y,
                    radius=obj.radius,
                    confidence=obj.confidence,
                    classification=classification,
                    src=self.id,
                    timestamp=sim_time,
                    buried=buried,
                )

                if is_new or updated:
                    new_mines += 1

            elif obj.kind == "obstacle":
                self.fused_map.add_obstacle(obj.x, obj.y, obj.radius, self.id, sim_time)

        return new_mines

    # -----------------------
    # Formation / survey
    # -----------------------
    def _update_formation_error(self, est, sim_time: float):
        if est.pos[2] < 0.5:
            self.formation_error = 999.0
            return

        target = self.allocator.formation_target(sim_time, est.pos)
        self.formation_error = float(np.linalg.norm(target[:2] - est.pos[:2]))

    def _update_survey(self, sim_time: float, est):
        sector = self.allocator.assigned_sector(sim_time)
        if sector != self.current_sector:
            self.current_sector = sector
            self.survey_waypoints = self.allocator.survey_waypoints(sim_time)
            self.survey_index = 0

        if self.survey_waypoints and self.survey_index < len(self.survey_waypoints):
            wp = self.survey_waypoints[self.survey_index]
            if np.linalg.norm(np.array(wp[:2]) - est.pos[:2]) < 1.5:
                self.survey_index += 1

        if self.survey_waypoints:
            idx = min(self.survey_index, len(self.survey_waypoints) - 1)
            self.current_waypoint = self.survey_waypoints[idx]

    # -----------------------
    # Safe path
    # -----------------------
    def _generate_safe_path(self, est):
        alt = float(self.cfg["formation"]["altitude_m"])
        goal_x = float(self.cfg["field"]["length_m"]) - float(self.cfg["field"]["exit_zone_length_m"]) / 2.0
        goal_y = float(self.cfg["field"]["width_m"]) / 2.0

        path = plan_safe_path(
            grid=self.fused_map.grid,
            start_xy=(float(est.pos[0]), float(est.pos[1])),
            goal_xy=(goal_x, goal_y),
            altitude_m=alt,
        )

        if path:
            self.path = path
            self.path_version += 1
            self.path_index = 0
            self.fused_map.set_path(path)

        self.mission.safe_path_requested = False

    # -----------------------
    # Control
    # -----------------------
    def _local_avoidance(self, est, desired_xy: np.ndarray) -> np.ndarray:
        rep = np.zeros(2, dtype=float)
        pos2 = est.pos[:2]

        # Mines
        for mine in self.fused_map.mines_near(pos2, 3.0):
            dvec = pos2 - np.array([mine.x, mine.y])
            d = max(1e-3, float(np.linalg.norm(dvec)))
            safe_r = mine.radius + float(self.cfg["mission"]["mine_clearance_m"])
            if d < safe_r + 1.0:
                gain = 2.0 * (safe_r + 1.0 - d)
                rep += (dvec / d) * gain

        # Obstacles
        for ox, oy, orad in self.fused_map.obstacles_near(pos2, 3.0):
            dvec = pos2 - np.array([ox, oy])
            d = max(1e-3, float(np.linalg.norm(dvec)))
            safe_r = orad + 0.75
            if d < safe_r + 1.0:
                gain = 1.5 * (safe_r + 1.0 - d)
                rep += (dvec / d) * gain

        # Field boundaries
        margin = 1.0
        length = float(self.cfg["field"]["length_m"])
        width = float(self.cfg["field"]["width_m"])

        if pos2[0] < margin:
            rep[0] += 1.5 * (margin - pos2[0])
        if pos2[0] > length - margin:
            rep[0] -= 1.5 * (pos2[0] - (length - margin))
        if pos2[1] < margin:
            rep[1] += 1.5 * (margin - pos2[1])
        if pos2[1] > width - margin:
            rep[1] -= 1.5 * (pos2[1] - (width - margin))

        return desired_xy + rep

    def _path_follow_velocity(self, est) -> np.ndarray:
        if not self.path:
            return np.zeros(3)

        pos = est.pos
        while self.path_index < len(self.path) - 1:
            tx, ty, tz = self.path[self.path_index]
            if np.hypot(tx - pos[0], ty - pos[1]) < 1.2:
                self.path_index += 1
            else:
                break

        tx, ty, tz = self.path[self.path_index]
        target = np.array([tx, ty, tz], dtype=float)

        desired = 0.8 * (target - pos)
        desired[2] = clamp(desired[2], -0.8, 0.8)
        return desired

    def _human_follow_velocity(self, est) -> np.ndarray:
        if self.last_human is None:
            return np.zeros(3)

        target = np.array([self.last_human.x, self.last_human.y, float(self.cfg["formation"]["altitude_m"])])
        vec = target - est.pos

        # Keep a small standoff.
        horiz = vec[:2]
        d = float(np.linalg.norm(horiz))
        if d > 2.5:
            desired = np.array([0.8 * vec[0], 0.8 * vec[1], 0.5 * vec[2]])
        else:
            desired = np.array([-0.2 * horiz[0], -0.2 * horiz[1], 0.5 * vec[2]])

        return desired

    def _compute_control(self, sim_time: float, dt: float, est) -> ControlCommand:
        cmd = ControlCommand()

        mode = self.mission.mode

        if mode == "terminate":
            cmd.armed = False
            cmd.kill = True
            return cmd

        if mode == "disarm":
            cmd.armed = False
            cmd.kill = False
            return cmd

        cmd.armed = True
        cmd.kill = False

        alt_target = float(self.cfg["formation"]["altitude_m"])
        max_speed = float(self.cfg["drone"]["max_speed_mps"])
        max_climb = float(self.cfg["drone"]["max_climb_mps"])

        desired = np.zeros(3, dtype=float)

        if mode == "hold":
            desired[:] = 0.0

        elif mode == "takeoff":
            desired[0] = 0.0
            desired[1] = 0.0
            desired[2] = clamp(1.2 * (alt_target - est.pos[2]), 0.2, max_climb)

        elif mode == "land":
            desired[0] = 0.0
            desired[1] = 0.0
            desired[2] = -0.6

        elif mode == "formation":
            target = self.allocator.formation_target(sim_time, est.pos)
            desired = 1.2 * (target - est.pos)

        elif mode == "survey":
            if self.current_waypoint is not None:
                wp = np.array(self.current_waypoint, dtype=float)
                desired = 0.8 * (wp - est.pos)
                desired[2] = clamp(1.0 * (alt_target - est.pos[2]), -0.6, 0.8)
            else:
                desired = np.zeros(3)

        elif mode == "path_follow":
            desired = self._path_follow_velocity(est)

        elif mode == "human_follow":
            desired = self._human_follow_velocity(est)

        elif mode == "avoid":
            desired = np.zeros(3)

        elif mode in {"map", "sync"}:
            desired = np.zeros(3)

        # Apply local avoidance in horizontal plane for flying modes.
        if mode not in {"land", "takeoff"}:
            desired[:2] = self._local_avoidance(est, desired[:2])

        # Limit horizontal speed.
        speed = float(np.linalg.norm(desired[:2]))
        if speed > max_speed:
            desired[:2] *= max_speed / speed

        cmd.vx = float(desired[0])
        cmd.vy = float(desired[1])
        cmd.vz = float(clamp(desired[2], -max_climb, max_climb))

        if speed > 0.3:
            cmd.yaw = float(np.arctan2(desired[1], desired[0]))
        else:
            cmd.yaw = float(est.yaw)

        return cmd

    # -----------------------
    # Communication TX
    # -----------------------
    def _send_messages(self, sim_time: float, est, network):
        hb = HeartbeatMessage(
            src=self.id,
            time=sim_time,
            pos=(float(est.pos[0]), float(est.pos[1]), float(est.pos[2])),
            vel=(float(est.vel[0]), float(est.vel[1]), float(est.vel[2])),
            yaw=float(est.yaw),
            battery=float(self.battery.percent()),
            task=self.mission.task,
            state=self.mission.fsm.state.name,
            health="OK",
        )
        network.broadcast(self.id, hb, sim_time)

        # Mines
        for mine in self.fused_map.mines.pop_dirty():
            msg = MineMessage(
                src=self.id,
                time=sim_time,
                mine_id=mine.uid,
                x=float(mine.x),
                y=float(mine.y),
                radius=float(mine.radius),
                confidence=float(mine.confidence),
                classification=mine.classification,
                buried=mine.buried,
                first_source=mine.first_source,
            )
            network.broadcast(self.id, msg, sim_time)

        # Explored area
        footprint = self._camera_footprint_radius(est.pos[2])
        exp = ExploredMessage(
            src=self.id,
            time=sim_time,
            x=float(est.pos[0]),
            y=float(est.pos[1]),
            radius=float(footprint),
        )
        network.broadcast(self.id, exp, sim_time)

        # Path
        if self.path_version > self.last_sent_path_version and self.path:
            pmsg = PathMessage(
                src=self.id,
                time=sim_time,
                path_version=self.path_version,
                points=list(self.path),
            )
            network.broadcast(self.id, pmsg, sim_time)
            self.last_sent_path_version = self.path_version

    # -----------------------
    # Power/workload/telemetry
    # -----------------------
    def _compute_workload(self, sample, perception_ran: bool) -> float:
        w = 12.0
        if sample.gyro is not None:
            w += 8.0
        if sample.flow_vx is not None:
            w += 8.0
        if sample.camera is not None:
            w += 22.0
        if perception_ran:
            w += 20.0
        if self.map_limiter.last >= 0:
            w += 10.0
        w += 8.0
        return float(np.clip(w, 0.0, 100.0))

    def _estimate_power(self, est, cmd: ControlCommand, workload_pct: float) -> float:
        fallback_hover = float(self.cfg["power"]["fallback_hover_w"])
        fallback_avionics = float(self.cfg["power"]["fallback_avionics_w"])

        hw_power, missing = self.hardware.total_power_w()
        if hw_power is not None and not missing:
            avionics = float(hw_power)
        else:
            avionics = fallback_avionics * (0.7 + 0.3 * workload_pct / 100.0)

        speed = float(np.linalg.norm(est.vel[:2]))
        if cmd.armed and est.pos[2] > 0.1:
            propulsion = fallback_hover * (0.85 + 0.25 * speed)
        else:
            propulsion = 5.0

        return float(avionics + propulsion)

    def _min_mine_clearance_estimate(self, est) -> float:
        best = 999.0
        for mine in self.fused_map.mines.mines.values():
            d = float(np.hypot(mine.x - est.pos[0], mine.y - est.pos[1]))
            clearance = d - mine.radius
            if clearance < best:
                best = clearance
        return float(best)

    def _update_telemetry(self, sim_time: float, est, explored_pct: float, network):
        self.link_quality = network.recent_quality()
        self.min_mine_clearance = self._min_mine_clearance_estimate(est)

        self.telemetry = {
            "id": self.id,
            "time": sim_time,
            "pos": est.pos.copy(),
            "alt": float(est.pos[2]),
            "vel": est.vel.copy(),
            "speed": float(norm2(est.vel)),
            "heading": float(est.yaw),
            "battery_pct": float(self.battery.percent()),
            "cpu_pct": float(self.computer.cpu_pct),
            "ram_pct": float(self.computer.ram_pct),
            "temp_c": float(self.computer.temp_c),
            "mission_state": self.mission.fsm.state.name,
            "task": self.mission.task,
            "comm_quality": float(self.link_quality),
            "mines_detected": len(self.fused_map.mines.mines),
            "unique_mines_contributed": self.fused_map.mines.unique_count(self.id),
            "scanned_area_pct": 100.0 * explored_pct,
            "loc_uncertainty_m": float(est.uncertainty_xy),
            "min_mine_clearance_m": float(self.min_mine_clearance),
            "formation_error_m": float(self.formation_error),
        }