from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

from swarm_sim.utils.math_utils import RateLimiter, yaw_rotation


@dataclass
class CameraDetection:
    label: str
    body_x: float
    body_y: float
    confidence: float
    radius: float
    buried_cue: bool = False


@dataclass
class SensorSample:
    time: float
    gyro: Optional[np.ndarray] = None
    accel: Optional[np.ndarray] = None
    baro_alt: Optional[float] = None
    mag_yaw: Optional[float] = None
    flow_vx: Optional[float] = None
    flow_vy: Optional[float] = None
    flow_quality: Optional[float] = None
    tf_range: Optional[float] = None
    vl53_near: Optional[float] = None
    camera: Optional[List[CameraDetection]] = None


class SensorSuite:
    """
    Simulates:
      IMU, barometer, magnetometer, PMW3901 optical flow,
      TF-Luna, VL53L5CX, camera.

    No GPS is present.
    """

    def __init__(self, cfg: dict, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)

        self.state_limiter = RateLimiter(cfg["rates"]["state_hz"])
        self.flow_limiter = RateLimiter(cfg["rates"]["flow_hz"])
        self.range_limiter = RateLimiter(cfg["rates"]["range_hz"])
        self.camera_limiter = RateLimiter(cfg["rates"]["camera_hz"])

        self.barometer_bias = float(self.rng.normal(0.0, 0.05))
        self.mag_bias = float(self.rng.normal(0.0, 0.02))
        self.flow_bias = np.array([0.02, 0.02])

    def measure(self, t: float, truth, world) -> SensorSample:
        sample = SensorSample(time=t)

        if self.state_limiter.tick(t):
            sample.gyro = truth.gyro + self.rng.normal(0.0, 0.01, size=3)
            sample.accel = np.array([0.0, 0.0, 9.81]) + self.rng.normal(0.0, 0.05, size=3)
            sample.baro_alt = float(truth.pos[2] + self.barometer_bias + self.rng.normal(0.0, 0.05))
            sample.mag_yaw = float(truth.yaw + self.mag_bias + self.rng.normal(0.0, 0.03))

        if self.flow_limiter.tick(t):
            body_vel = yaw_rotation(-truth.yaw) @ truth.vel[:2]
            q = float(np.clip(0.9 - 0.04 * max(0.0, truth.pos[2] - 5.0) + self.rng.normal(0, 0.05), 0.0, 1.0))
            sample.flow_vx = float(body_vel[0] + self.flow_bias[0] + self.rng.normal(0.0, 0.05))
            sample.flow_vy = float(body_vel[1] + self.flow_bias[1] + self.rng.normal(0.0, 0.05))
            sample.flow_quality = q

        if self.range_limiter.tick(t):
            if truth.pos[2] < 8.0:
                sample.tf_range = float(max(0.0, truth.pos[2] + self.rng.normal(0.0, 0.03)))
            else:
                sample.tf_range = None

        if self.camera_limiter.tick(t):
            sample.camera = self._camera_measure(t, truth, world)

        # VL53L5CX: nearest obstacle in forward cone.
        if self.range_limiter.tick(t + 0.001):
            sample.vl53_near = self._vl53_near(truth, world)

        return sample

    def _camera_measure(self, t: float, truth, world) -> List[CameraDetection]:
        detections: List[CameraDetection] = []

        z = float(truth.pos[2])
        if z < 0.5:
            return detections

        fov = np.deg2rad(float(self.cfg["camera"]["fov_deg"]))
        ground_radius = z * np.tan(fov / 2.0)
        lighting = world.lighting_at(t)

        yaw_mat = yaw_rotation(-truth.yaw)

        # Mines
        for mine in world.mines:
            d = np.hypot(mine.x - truth.pos[0], mine.y - truth.pos[1])
            if d > ground_radius:
                continue

            if mine.buried:
                base_p = float(self.cfg["camera"].get("buried_cue_probability", 0.7))
                label = "mine_buried_cue"
            else:
                base_p = float(self.cfg["camera"].get("mine_detection_probability", 0.85))
                label = "mine_surface"

            alt_factor = float(np.clip(1.2 - 0.06 * z, 0.25, 1.0))
            p_det = float(np.clip(base_p * lighting * alt_factor, 0.0, 0.98))

            if self.rng.random() < p_det:
                delta_world = np.array([mine.x - truth.pos[0], mine.y - truth.pos[1]])
                body = yaw_mat @ delta_world
                body += self.rng.normal(0.0, 0.10 + 0.02 * z, size=2)

                conf = float(np.clip(p_det * self.rng.uniform(0.75, 1.05), 0.0, 0.99))
                detections.append(
                    CameraDetection(
                        label=label,
                        body_x=float(body[0]),
                        body_y=float(body[1]),
                        confidence=conf,
                        radius=float(mine.radius * self.rng.normal(1.0, 0.1)),
                        buried_cue=mine.buried,
                    )
                )

        # Obstacles
        for obs in world.obstacles:
            d = np.hypot(obs.x - truth.pos[0], obs.y - truth.pos[1])
            if d > ground_radius * 1.2:
                continue

            if self.rng.random() < 0.55:
                delta_world = np.array([obs.x - truth.pos[0], obs.y - truth.pos[1]])
                body = yaw_mat @ delta_world
                body += self.rng.normal(0.0, 0.12, size=2)
                detections.append(
                    CameraDetection(
                        label="obstacle",
                        body_x=float(body[0]),
                        body_y=float(body[1]),
                        confidence=float(self.rng.uniform(0.55, 0.90)),
                        radius=float(obs.radius),
                        buried_cue=False,
                    )
                )

        # False positives
        for fp in world.false_positives:
            d = np.hypot(fp.x - truth.pos[0], fp.y - truth.pos[1])
            if d > ground_radius:
                continue

            fp_rate = float(self.cfg["camera"].get("false_positive_rate", 0.02))
            if self.rng.random() < (fp_rate * 25.0):
                delta_world = np.array([fp.x - truth.pos[0], fp.y - truth.pos[1]])
                body = yaw_mat @ delta_world
                body += self.rng.normal(0.0, 0.10, size=2)
                detections.append(
                    CameraDetection(
                        label="mine_like_false_positive",
                        body_x=float(body[0]),
                        body_y=float(body[1]),
                        confidence=float(self.rng.uniform(0.45, 0.80)),
                        radius=float(fp.radius),
                        buried_cue=False,
                    )
                )

        # Human
        hd = np.hypot(world.human.x - truth.pos[0], world.human.y - truth.pos[1])
        if hd <= ground_radius * 1.5 and world.human.visible:
            if self.rng.random() < 0.85:
                delta_world = np.array([world.human.x - truth.pos[0], world.human.y - truth.pos[1]])
                body = yaw_mat @ delta_world
                body += self.rng.normal(0.0, 0.15, size=2)
                detections.append(
                    CameraDetection(
                        label="human",
                        body_x=float(body[0]),
                        body_y=float(body[1]),
                        confidence=float(self.rng.uniform(0.65, 0.95)),
                        radius=0.35,
                        buried_cue=False,
                    )
                )

        return detections

    def _vl53_near(self, truth, world) -> Optional[float]:
        best = None
        yaw = truth.yaw

        for obs in world.obstacles:
            dx = obs.x - truth.pos[0]
            dy = obs.y - truth.pos[1]
            d = np.hypot(dx, dy)
            if d > 4.0:
                continue

            bearing = np.arctan2(dy, dx)
            ang_err = abs((bearing - yaw + np.pi) % (2 * np.pi) - np.pi)
            if ang_err < np.deg2rad(35.0):
                if best is None or d < best:
                    best = float(d)

        return best