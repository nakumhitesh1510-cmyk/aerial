from __future__ import annotations

import numpy as np


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def yaw_rotation(yaw: float) -> np.ndarray:
    c = np.cos(yaw)
    s = np.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=float)


def body_to_world(yaw: float, body_vec: np.ndarray) -> np.ndarray:
    return yaw_rotation(yaw) @ np.asarray(body_vec, dtype=float)


def norm2(vec: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(vec, dtype=float)))


class RateLimiter:
    """Fixed-rate scheduler helper."""

    def __init__(self, hz: float):
        self.period = 1.0 / max(1e-6, float(hz))
        self.last = -1e9

    def tick(self, t: float) -> bool:
        if t + 1e-9 >= self.last + self.period:
            self.last = t
            return True
        return False