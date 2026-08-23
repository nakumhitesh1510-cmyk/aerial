from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from swarm_sim.utils.math_utils import wrap_angle, yaw_rotation, clamp


@dataclass
class EstimatedState:
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    cov: np.ndarray = field(default_factory=lambda: np.ones(6) * 0.1)
    uncertainty_xy: float = 0.3
    uncertainty_z: float = 0.2


class ComplementaryEstimator:
    """
    EKF/UKF-compatible interface, currently implemented as a robust
    complementary filter for Part 1.

    Absolute external positioning is intentionally absent.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.state = EstimatedState()
        self.last_time = None

    def initialize(self, pos: np.ndarray, yaw: float):
        self.state.pos = np.asarray(pos, dtype=float).copy()
        self.state.yaw = float(yaw)
        xy_u = float(self.cfg["localization"].get("initial_xy_uncertainty_m", 0.25))
        z_u = float(self.cfg["localization"].get("initial_z_uncertainty_m", 0.2))
        self.state.cov = np.array([xy_u, xy_u, z_u, 0.2, 0.2, 0.1], dtype=float)
        self._update_uncertainty()

    def _update_uncertainty(self):
        self.state.uncertainty_xy = float(np.sqrt(self.state.cov[0] ** 2 + self.state.cov[1] ** 2))
        self.state.uncertainty_z = float(abs(self.state.cov[2]))

    def update(self, sample, dt: float):
        st = self.state

        # IMU prediction: yaw rate integration.
        if sample.gyro is not None:
            st.yaw = wrap_angle(st.yaw + float(sample.gyro[2]) * dt)
            st.cov[5] += 0.02 * dt

        # Optical flow velocity update.
        if sample.flow_vx is not None and sample.flow_quality is not None and sample.flow_quality > 0.25:
            body_vel = np.array([sample.flow_vx, sample.flow_vy], dtype=float)
            world_vel = yaw_rotation(st.yaw) @ body_vel

            alpha = 0.35
            st.vel[0] = alpha * st.vel[0] + (1.0 - alpha) * world_vel[0]
            st.vel[1] = alpha * st.vel[1] + (1.0 - alpha) * world_vel[1]

            st.cov[3] = max(0.03, st.cov[3] * 0.92)
            st.cov[4] = max(0.03, st.cov[4] * 0.92)
            st.cov[0] = max(0.05, st.cov[0] * 0.995)
            st.cov[1] = max(0.05, st.cov[1] * 0.995)

        # Magnetometer yaw update.
        if sample.mag_yaw is not None:
            yaw_err = wrap_angle(sample.mag_yaw - st.yaw)
            st.yaw = wrap_angle(st.yaw + 0.10 * yaw_err)
            st.cov[5] = max(0.02, st.cov[5] * 0.90)

        # Altitude update: trust TF-Luna more than barometer.
        z_meas = None
        if sample.tf_range is not None:
            z_meas = float(sample.tf_range)
            if sample.baro_alt is not None:
                z_meas = 0.75 * z_meas + 0.25 * float(sample.baro_alt)
        elif sample.baro_alt is not None:
            z_meas = float(sample.baro_alt)

        if z_meas is not None:
            prev_z = st.pos[2]
            st.pos[2] = 0.70 * st.pos[2] + 0.30 * z_meas
            vz_inst = (st.pos[2] - prev_z) / max(dt, 1e-6)
            st.vel[2] = 0.65 * st.vel[2] + 0.35 * clamp(vz_inst, -2.0, 2.0)
            st.cov[2] = max(0.03, st.cov[2] * 0.90)
        else:
            st.cov[2] += 0.01 * dt

        # Position integration.
        st.pos += st.vel * dt
        st.pos[2] = max(0.0, st.pos[2])

        # Position uncertainty grows slowly without absolute fixes.
        st.cov[0] += 0.004 * dt
        st.cov[1] += 0.004 * dt

        self._update_uncertainty()

    def get_state(self) -> EstimatedState:
        return EstimatedState(
            pos=self.state.pos.copy(),
            vel=self.state.vel.copy(),
            roll=self.state.roll,
            pitch=self.state.pitch,
            yaw=self.state.yaw,
            cov=self.state.cov.copy(),
            uncertainty_xy=self.state.uncertainty_xy,
            uncertainty_z=self.state.uncertainty_z,
        )
