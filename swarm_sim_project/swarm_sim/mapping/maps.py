from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple
import numpy as np


class OccupancyGrid:
    def __init__(self, length_m: float, width_m: float, resolution_m: float):
        self.length = float(length_m)
        self.width = float(width_m)
        self.res = float(resolution_m)

        self.nx = int(np.ceil(self.length / self.res))
        self.ny = int(np.ceil(self.width / self.res))

        self.explored = np.zeros((self.ny, self.nx), dtype=bool)
        self.obstacle = np.zeros((self.ny, self.nx), dtype=bool)
        self.mine = np.zeros((self.ny, self.nx), dtype=bool)
        self.blocked = np.zeros((self.ny, self.nx), dtype=bool)
        self.path = np.zeros((self.ny, self.nx), dtype=bool)

    def world_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        col = int(np.floor(x / self.res))
        row = int(np.floor(y / self.res))
        return col, row

    def cell_to_world(self, col: int, row: int) -> Tuple[float, float]:
        return (float((col + 0.5) * self.res), float((row + 0.5) * self.res))

    def in_bounds(self, col: int, row: int) -> bool:
        return 0 <= col < self.nx and 0 <= row < self.ny

    def _mask(self, x: float, y: float, radius: float):
        col, row = self.world_to_cell(x, y)
        rad = int(np.ceil(radius / self.res))

        rmin = max(0, row - rad)
        rmax = min(self.ny, row + rad + 1)
        cmin = max(0, col - rad)
        cmax = min(self.nx, col + rad + 1)

        if rmin >= rmax or cmin >= cmax:
            return None

        yy, xx = np.ogrid[rmin:rmax, cmin:cmax]
        mask = (xx - col) ** 2 + (yy - row) ** 2 <= rad ** 2
        return rmin, rmax, cmin, cmax, mask

    def stamp_circle(self, x: float, y: float, radius: float, layer: str):
        m = self._mask(x, y, radius)
        if m is None:
            return
        rmin, rmax, cmin, cmax, mask = m

        if layer == "explored":
            self.explored[rmin:rmax, cmin:cmax][mask] = True
        elif layer == "obstacle":
            self.obstacle[rmin:rmax, cmin:cmax][mask] = True
            self.blocked[rmin:rmax, cmin:cmax][mask] = True
        elif layer == "mine":
            self.mine[rmin:rmax, cmin:cmax][mask] = True
            self.blocked[rmin:rmax, cmin:cmax][mask] = True
        elif layer == "path":
            self.path[rmin:rmax, cmin:cmax][mask] = True

    def stamp_circle_new(self, x: float, y: float, radius: float, layer: str = "explored") -> float:
        m = self._mask(x, y, radius)
        if m is None:
            return 0.0
        rmin, rmax, cmin, cmax, mask = m

        if layer != "explored":
            self.stamp_circle(x, y, radius, layer)
            return 0.0

        before = int(np.count_nonzero(self.explored[rmin:rmax, cmin:cmax][mask]))
        total = int(np.count_nonzero(mask))
        self.explored[rmin:rmax, cmin:cmax][mask] = True
        new_cells = total - before
        return float(new_cells) / float(max(1, total))


@dataclass
class MineEstimate:
    uid: str
    x: float
    y: float
    radius: float
    confidence: float
    classification: str
    buried: bool
    first_source: str
    source_ids: Set[str]
    timestamp: float


class MineMap:
    def __init__(self):
        self.mines: Dict[str, MineEstimate] = {}
        self.dirty: List[str] = []
        self._counter = 0

    def find_near(self, x: float, y: float, threshold: float):
        best = None
        best_d = 1e9
        for m in self.mines.values():
            d = float(np.hypot(m.x - x, m.y - y))
            if d < max(threshold, m.radius + 0.35) and d < best_d:
                best = m
                best_d = d
        return best

    def add(
        self,
        x: float,
        y: float,
        radius: float,
        confidence: float,
        classification: str,
        src: str,
        timestamp: float,
        buried: bool = False,
    ):
        near = self.find_near(x, y, max(0.45, radius + 0.25))

        if near is not None:
            old_conf = float(near.confidence)
            new_conf = 1.0 - (1.0 - old_conf) * (1.0 - float(confidence))
            w_old = old_conf / max(1e-6, old_conf + confidence)
            w_new = confidence / max(1e-6, old_conf + confidence)

            near.x = float(w_old * near.x + w_new * x)
            near.y = float(w_old * near.y + w_new * y)
            near.radius = float(max(near.radius, radius))
            near.confidence = float(np.clip(new_conf, 0.0, 0.99))
            near.source_ids.add(src)
            near.timestamp = float(timestamp)

            if near.uid not in self.dirty:
                self.dirty.append(near.uid)

            return False, near.uid, near, True

        self._counter += 1
        uid = f"M{self._counter:04d}"
        mine = MineEstimate(
            uid=uid,
            x=float(x),
            y=float(y),
            radius=float(radius),
            confidence=float(np.clip(confidence, 0.0, 0.99)),
            classification=str(classification),
            buried=bool(buried),
            first_source=src,
            source_ids={src},
            timestamp=float(timestamp),
        )
        self.mines[uid] = mine
        self.dirty.append(uid)
        return True, uid, mine, False

    def pop_dirty(self) -> List[MineEstimate]:
        out = []
        for uid in self.dirty:
            if uid in self.mines:
                out.append(self.mines[uid])
        self.dirty.clear()
        return out

    def unique_count(self, src: str) -> int:
        return sum(1 for m in self.mines.values() if m.first_source == src)


class FusedMap:
    """
    Per-drone fused map.
    Each drone maintains its own version; global swarm knowledge emerges
    through communication and merging.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.grid = OccupancyGrid(
            length_m=float(cfg["field"]["length_m"]),
            width_m=float(cfg["field"]["width_m"]),
            resolution_m=float(cfg["mapping"]["resolution_m"]),
        )
        self.mines = MineMap()
        self.obstacles: List[Tuple[float, float, float]] = []
        self.path: List[Tuple[float, float, float]] = []
        self.path_version = 0
        self.clearance = float(cfg["mission"]["mine_clearance_m"])
        self.redundancy: List[float] = []

    def add_explored(self, x: float, y: float, radius: float, src: str, timestamp: float):
        new_fraction = self.grid.stamp_circle_new(x, y, radius, "explored")
        self.redundancy.append(1.0 - new_fraction)
        if len(self.redundancy) > 500:
            self.redundancy.pop(0)

    def add_mine(
        self,
        x: float,
        y: float,
        radius: float,
        confidence: float,
        classification: str,
        src: str,
        timestamp: float,
        buried: bool = False,
    ):
        is_new, uid, mine, updated = self.mines.add(
            x=x,
            y=y,
            radius=radius,
            confidence=confidence,
            classification=classification,
            src=src,
            timestamp=timestamp,
            buried=buried,
        )

        if is_new or updated:
            self.grid.stamp_circle(mine.x, mine.y, mine.radius + self.clearance, "mine")

        return is_new, uid, mine, updated

    def add_obstacle(self, x: float, y: float, radius: float, src: str, timestamp: float):
        x = float(x)
        y = float(y)
        radius = float(radius)

        # Duplicate suppression: merge nearby obstacle estimates.
        for i, (ox, oy, orad) in enumerate(self.obstacles):
            d = float(np.hypot(ox - x, oy - y))
            merge_distance = max(0.75, radius + orad + 0.20)

            if d <= merge_distance:
                # Merge the new observation into the existing obstacle.
                nx = 0.5 * ox + 0.5 * x
                ny = 0.5 * oy + 0.5 * y
                nr = max(orad, radius)

                self.obstacles[i] = (float(nx), float(ny), float(nr))
                self.grid.stamp_circle(nx, ny, nr + 0.5 * self.clearance, "obstacle")
                return

        self.obstacles.append((x, y, radius))

        # Safety cap to prevent unbounded growth in long runs.
        if len(self.obstacles) > 800:
            self.obstacles = self.obstacles[-800:]

        self.grid.stamp_circle(x, y, radius + 0.5 * self.clearance, "obstacle")
    

    def set_path(self, path: List[Tuple[float, float, float]]):
        self.path = list(path)
        self.path_version += 1
        for x, y, _ in self.path:
            self.grid.stamp_circle(x, y, 0.4, "path")

    def explored_fraction(self) -> float:
        return float(np.count_nonzero(self.grid.explored) / max(1, self.grid.explored.size))

    def redundant_fraction(self) -> float:
        if not self.redundancy:
            return 0.0
        return float(np.mean(self.redundancy))

    def mines_near(self, pos: np.ndarray, radius: float):
        out = []
        for m in self.mines.mines.values():
            if np.hypot(m.x - pos[0], m.y - pos[1]) <= radius:
                out.append(m)
        return out

    def obstacles_near(self, pos: np.ndarray, radius: float):
        out = []
        for x, y, r in self.obstacles:
            if np.hypot(x - pos[0], y - pos[1]) <= radius:
                out.append((x, y, r))
        return out