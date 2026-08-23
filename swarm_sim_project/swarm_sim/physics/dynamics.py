from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from swarm_sim.utils.math_utils import clamp, wrap_angle


@dataclass
class ControlCommand:
    armed: bool = False
    kill: bool = False
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw: float = 0.0
    source: str = "PI"


@dataclass
class GroundTruthState:
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    gyro: np.ndarray = field(default_factory=lambda: np.zeros(3))


class DronePlant:
    """
    Simulated quad plant plus Kakute-H7-like low-level controller.

    The companion computer sends high-level velocity/yaw commands.
    The flight controller stabilizes attitude/rate and produces the motion.
    """

    def __init__(self, init_pos: np.ndarray, init_yaw: float, cfg: dict, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.pos = np.asarray(init_pos, dtype=float).copy()
        self.vel = np.zeros(3, dtype=float)
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = float(init_yaw)
        self.gyro = np.zeros(3, dtype=float)

        self.mass_g = float(cfg["mass"].get("dynamics_fallback_g", 650.0))
        self.kp_vel = float(cfg["drone"].get("kp_vel", 2.0))
        self.max_speed = float(cfg["drone"].get("max_speed_mps", 3.0))
        self.max_climb = float(cfg["drone"].get("max_climb_mps", 1.2))

        self._prev_roll = 0.0
        self._prev_pitch = 0.0
        self._prev_yaw = self.yaw

    def get_truth(self) -> GroundTruthState:
        return GroundTruthState(
            pos=self.pos.copy(),
            vel=self.vel.copy(),
            roll=self.roll,
            pitch=self.pitch,
            yaw=self.yaw,
            gyro=self.gyro.copy(),
        )

    def step(self, dt: float, cmd: ControlCommand, wind: np.ndarray):
        old_roll, old_pitch, old_yaw = self.roll, self.pitch, self.yaw

        if cmd.kill:
            # Flight termination: no controlled flight.
            self.vel *= 0.2
            self.pos[2] = max(0.0, self.pos[2] - 2.0 * dt)
            self.roll = 0.0
            self.pitch = 0.0
            self.gyro = np.zeros(3)
            return

        if not cmd.armed:
            target_vel = np.zeros(3)
        else:
            target_vel = np.array([cmd.vx, cmd.vy, cmd.vz], dtype=float)
            target_vel[0] = clamp(target_vel[0], -self.max_speed, self.max_speed)
            target_vel[1] = clamp(target_vel[1], -self.max_speed, self.max_speed)
            target_vel[2] = clamp(target_vel[2], -self.max_climb, self.max_climb)

        accel_cmd = self.kp_vel * (target_vel - self.vel)
        accel_cmd = np.clip(accel_cmd, -4.0, 4.0)

        # Very small wind effect.
        accel_cmd += 0.15 * wind

        self.vel += accel_cmd * dt

        # Ground constraint
        if self.pos[2] <= 0.0 and self.vel[2] < 0.0:
            self.pos[2] = 0.0
            self.vel[2] = 0.0

        self.pos += self.vel * dt

        # Soft field boundaries
        length = float(self.cfg["field"]["length_m"])
        width = float(self.cfg["field"]["width_m"])
        if self.pos[0] < 0.0:
            self.pos[0] = 0.0
            self.vel[0] = max(0.0, self.vel[0])
        if self.pos[0] > length:
            self.pos[0] = length
            self.vel[0] = min(0.0, self.vel[0])
        if self.pos[1] < 0.0:
            self.pos[1] = 0.0
            self.vel[1] = max(0.0, self.vel[1])
        if self.pos[1] > width:
            self.pos[1] = width
            self.vel[1] = min(0.0, self.vel[1])

        # Attitude response from horizontal acceleration.
        g = 9.81
        pitch_target = clamp(accel_cmd[0] / g, -0.35, 0.35)
        roll_target = clamp(-accel_cmd[1] / g, -0.35, 0.35)

        alpha = 0.25
        self.pitch = alpha * pitch_target + (1 - alpha) * self.pitch
        self.roll = alpha * roll_target + (1 - alpha) * self.roll

        if cmd.armed and not cmd.kill:
            self.yaw = wrap_angle(self.yaw + 0.8 * wrap_angle(cmd.yaw - self.yaw) * dt)
        else:
            self.yaw = wrap_angle(self.yaw)

        eps = 1e-6
        self.gyro = np.array(
            [
                (self.roll - old_roll) / max(dt, eps),
                (self.pitch - old_pitch) / max(dt, eps),
                wrap_angle(self.yaw - old_yaw) / max(dt, eps),
            ]
        ) + self.rng.normal(0.0, 0.01, size=3)

        self._prev_roll, self._prev_pitch, self._prev_yaw = self.roll, self.pitch, self.yaw