from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from swarm_sim.utils.math_utils import body_to_world


@dataclass
class PerceptionObject:
    kind: str
    x: float
    y: float
    confidence: float
    radius: float = 0.15


class PerceptionPipeline:
    """
    Converts camera detections into world-frame perception objects.

    YOLO INTERFACE:
      This is the clean insertion point for a real YOLO detector.
      In Part 1, detections are simulated upstream by the camera sensor.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.min_conf = float(cfg["perception"].get("min_confidence", 0.55))
        self.yolo_enabled = bool(cfg["yolo"].get("enabled", False))
        self.yolo_model = None

        if self.yolo_enabled:
            # Intentionally optional. Do not hard-fail if ultralytics is not installed.
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(cfg["yolo"].get("model", "models/mines.pt"))
            except Exception:
                self.yolo_enabled = False
                self.yolo_model = None

    def process(self, sample, est_state) -> Optional[List[PerceptionObject]]:
        if sample.camera is None:
            return None

        objects: List[PerceptionObject] = []

        for det in sample.camera:
            if det.confidence < self.min_conf:
                continue

            world_offset = body_to_world(est_state.yaw, np.array([det.body_x, det.body_y]))
            x = float(est_state.pos[0] + world_offset[0])
            y = float(est_state.pos[1] + world_offset[1])

            objects.append(
                PerceptionObject(
                    kind=det.label,
                    x=x,
                    y=y,
                    confidence=float(det.confidence),
                    radius=float(max(0.05, det.radius)),
                )
            )

        return objects