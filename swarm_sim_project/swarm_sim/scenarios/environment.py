from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import numpy as np


@dataclass
class Mine:
    id: int
    x: float
    y: float
    radius: float
    buried: bool
    depth_mm: float
    cue: bool
    color: str
    texture: str


@dataclass
class Obstacle:
    id: int
    kind: str
    x: float
    y: float
    radius: float
    height_m: float


@dataclass
class FalsePositiveObject:
    id: int
    kind: str
    x: float
    y: float
    radius: float


@dataclass
class Human:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    visible: bool = True


class World:
    """
    Ground-truth environment.
    The autonomy stack must never use this directly except through simulated sensors.
    """

    def __init__(self, cfg: dict, seed: int | None = None):
        self.cfg = cfg
        self.seed = seed if seed is not None else cfg["simulation"].get("seed", 12345)
        self.rng = np.random.default_rng(self.seed)

        self.length = float(cfg["field"]["length_m"])
        self.width = float(cfg["field"]["width_m"])
        self.start_len = float(cfg["field"]["start_zone_length_m"])
        self.exit_len = float(cfg["field"]["exit_zone_length_m"])

        self.mines: List[Mine] = []
        self.obstacles: List[Obstacle] = []
        self.false_positives: List[FalsePositiveObject] = []
        self.human = Human(x=self.length - 12.0, y=self.width / 2.0)

        self._generate_mines()
        self._generate_obstacles()
        self._generate_false_positives()

    def _random_pos(self, x_min, x_max, y_min, y_max, existing, min_sep=0.5):
        for _ in range(300):
            x = float(self.rng.uniform(x_min, x_max))
            y = float(self.rng.uniform(y_min, y_max))
            ok = True
            for ex, ey in existing:
                if np.hypot(x - ex, y - ey) < min_sep:
                    ok = False
                    break
            if ok:
                return x, y
        return float(self.rng.uniform(x_min, x_max)), float(self.rng.uniform(y_min, y_max))

    def _generate_mines(self):
        mc = self.cfg["mines"]
        count = int(mc.get("count", 40))
        surface_fraction = float(mc.get("surface_fraction", 0.75))
        surface_count = int(round(count * surface_fraction))
        buried_count = count - surface_count

        colors = ["brown", "green", "gray", "sand", "black"]
        textures = ["matte", "glossy", "rough", "weathered"]

        existing = []
        x_min = self.start_len + 1.0
        x_max = self.length - self.exit_len - 1.0
        y_min = 1.0
        y_max = self.width - 1.0

        for i in range(count):
            x, y = self._random_pos(x_min, x_max, y_min, y_max, existing, min_sep=0.7)
            existing.append((x, y))

            buried = i >= surface_count
            radius = float(self.rng.uniform(mc["radius_min_m"], mc["radius_max_m"]))
            depth = 0.0
            if buried:
                depth = float(self.rng.uniform(mc["buried_depth_min_mm"], mc["buried_depth_max_mm"]))

            self.mines.append(
                Mine(
                    id=i,
                    x=x,
                    y=y,
                    radius=radius,
                    buried=buried,
                    depth_mm=depth,
                    cue=bool(mc.get("cue_visible", True)) if buried else False,
                    color=str(self.rng.choice(colors)),
                    texture=str(self.rng.choice(textures)),
                )
            )

        self.rng.shuffle(self.mines)

    def _generate_obstacles(self):
        oc = self.cfg["obstacles"]
        existing = []

        x_min = self.start_len + 0.5
        x_max = self.length - self.exit_len - 0.5
        y_min = 0.75
        y_max = self.width - 0.75

        oid = 0

        for _ in range(int(oc.get("tree_count", 0))):
            x, y = self._random_pos(x_min, x_max, y_min, y_max, existing, min_sep=1.0)
            existing.append((x, y))
            self.obstacles.append(
                Obstacle(
                    id=oid,
                    kind="tree",
                    x=x,
                    y=y,
                    radius=float(self.rng.uniform(0.20, 0.45)),
                    height_m=float(self.rng.uniform(2.0, 4.0)),
                )
            )
            oid += 1

        for _ in range(int(oc.get("pole_count", 0))):
            x, y = self._random_pos(x_min, x_max, y_min, y_max, existing, min_sep=1.0)
            existing.append((x, y))
            self.obstacles.append(
                Obstacle(
                    id=oid,
                    kind="pole",
                    x=x,
                    y=y,
                    radius=float(self.rng.uniform(0.05, 0.12)),
                    height_m=float(self.rng.uniform(1.5, 3.0)),
                )
            )
            oid += 1

        for _ in range(int(oc.get("unexpected_count", 0))):
            x, y = self._random_pos(x_min, x_max, y_min, y_max, existing, min_sep=0.8)
            existing.append((x, y))
            self.obstacles.append(
                Obstacle(
                    id=oid,
                    kind="unexpected",
                    x=x,
                    y=y,
                    radius=float(self.rng.uniform(0.15, 0.40)),
                    height_m=float(self.rng.uniform(0.5, 2.0)),
                )
            )
            oid += 1

    def _generate_false_positives(self):
        fp_count = int(self.cfg["obstacles"].get("false_positive_count", 0))
        existing = []

        x_min = self.start_len + 1.0
        x_max = self.length - self.exit_len - 1.0
        y_min = 1.0
        y_max = self.width - 1.0

        kinds = ["rock", "debris", "cloth", "shadow_patch", "metal_scrap"]

        for i in range(fp_count):
            x, y = self._random_pos(x_min, x_max, y_min, y_max, existing, min_sep=0.5)
            existing.append((x, y))
            self.false_positives.append(
                FalsePositiveObject(
                    id=i,
                    kind=str(self.rng.choice(kinds)),
                    x=x,
                    y=y,
                    radius=float(self.rng.uniform(0.05, 0.18)),
                )
            )

    def lighting_at(self, t: float) -> float:
        if not self.cfg["environment"].get("lighting_variable", True):
            return 1.0
        return float(np.clip(0.75 + 0.25 * np.sin(0.05 * t), 0.35, 1.0))

    def wind(self, t: float) -> np.ndarray:
        wmax = float(self.cfg["environment"].get("wind_mps_max", 0.0))
        return np.array(
            [
                0.35 * wmax * np.sin(0.10 * t),
                0.25 * wmax * np.cos(0.07 * t),
                0.0,
            ],
            dtype=float,
        )

    def step_human(self, t: float, dt: float):
        # Human walks back and forth in the field. This is ground truth only.
        base_x = self.length - 12.0
        self.human.x = float(base_x + 8.0 * np.sin(0.05 * t))
        self.human.y = float(self.width / 2.0 + 2.0 * np.sin(0.11 * t))
        self.human.vx = 8.0 * 0.05 * np.cos(0.05 * t)
        self.human.vy = 2.0 * 0.11 * np.cos(0.11 * t)

    def mines_near(self, pos: np.ndarray, radius: float):
        out = []
        for m in self.mines:
            if np.hypot(m.x - pos[0], m.y - pos[1]) <= radius:
                out.append(m)
        return out

    def obstacles_near(self, pos: np.ndarray, radius: float):
        out = []
        for o in self.obstacles:
            if np.hypot(o.x - pos[0], o.y - pos[1]) <= radius:
                out.append(o)
        return out