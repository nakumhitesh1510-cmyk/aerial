from __future__ import annotations

import heapq
from typing import List, Tuple
import numpy as np


def find_nearest_free(grid, col: int, row: int, max_radius: int = 8):
    if grid.in_bounds(col, row) and not grid.blocked[row, col]:
        return col, row

    for r in range(1, max_radius + 1):
        for dr in range(-r, r + 1):
            for dc in range(-r, r + 1):
                c = col + dc
                rr = row + dr
                if grid.in_bounds(c, rr) and not grid.blocked[rr, c]:
                    return c, rr
    return None


def astar(grid, start_xy: Tuple[float, float], goal_xy: Tuple[float, float]) -> List[Tuple[float, float]]:
    sx, sy = start_xy
    gx, gy = goal_xy

    scol, srow = grid.world_to_cell(sx, sy)
    gcol, grow = grid.world_to_cell(gx, gy)

    sfree = find_nearest_free(grid, scol, srow)
    gfree = find_nearest_free(grid, gcol, grow)

    if sfree is None or gfree is None:
        return []

    start = sfree
    goal = gfree

    def h(a, b):
        return float(np.hypot(a[0] - b[0], a[1] - b[1]))

    heap = [(h(start, goal), 0.0, start)]
    came = {}
    gscore = {start: 0.0}

    dirs = [
        (1, 0), (-1, 0), (0, 1), (0, -1),
        (1, 1), (1, -1), (-1, 1), (-1, -1),
    ]

    while heap:
        _, g, current = heapq.heappop(heap)

        if current == goal:
            path_cells = [current]
            while current in came:
                current = came[current]
                path_cells.append(current)
            path_cells.reverse()
            return [grid.cell_to_world(c, r) for c, r in path_cells]

        for dc, dr in dirs:
            nxt = (current[0] + dc, current[1] + dr)
            if not grid.in_bounds(nxt[0], nxt[1]):
                continue
            if grid.blocked[nxt[1], nxt[0]]:
                continue

            step_cost = 1.414 if dc != 0 and dr != 0 else 1.0
            tentative_g = g + step_cost

            if tentative_g < gscore.get(nxt, 1e9):
                gscore[nxt] = tentative_g
                came[nxt] = current
                heapq.heappush(heap, (tentative_g + h(nxt, goal), tentative_g, nxt))

    return []


def smooth_path(path: List[Tuple[float, float]], window: int = 3) -> List[Tuple[float, float]]:
    if len(path) < window:
        return path

    out = []
    half = window // 2
    for i in range(len(path)):
        lo = max(0, i - half)
        hi = min(len(path), i + half + 1)
        xs = [p[0] for p in path[lo:hi]]
        ys = [p[1] for p in path[lo:hi]]
        out.append((float(np.mean(xs)), float(np.mean(ys))))
    return out


def plan_safe_path(
    grid,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    altitude_m: float,
) -> List[Tuple[float, float, float]]:
    raw = astar(grid, start_xy, goal_xy)
    if not raw:
        return []

    raw = smooth_path(raw)
    return [(x, y, altitude_m) for x, y in raw]