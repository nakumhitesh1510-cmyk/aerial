from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle


DRONE_COLORS = ["tab:blue", "tab:orange", "tab:green"]


class SimulationDashboard:
    def __init__(self, sim, cfg: dict):
        self.sim = sim
        self.cfg = cfg
        self.vis_hz = float(cfg["dashboard"].get("vis_hz", 2.0))
        self.last_draw = -1e9

        self.show_gt = True
        self.show_maps = True

        plt.ion()
        self.fig = plt.figure(figsize=(16, 9))
        self.fig.canvas.manager.set_window_title("GPS-Denied 3-Drone Swarm Simulator")

        self.ax_field = self.fig.add_axes([0.04, 0.05, 0.58, 0.90])
        self.ax_status = self.fig.add_axes([0.64, 0.45, 0.35, 0.50])
        self.ax_hw = self.fig.add_axes([0.64, 0.05, 0.35, 0.38])

        self.ax_status.axis("off")
        self.ax_hw.axis("off")

        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        plt.show(block=False)

    def _on_key(self, event):
        if event.key == "g":
            self.show_gt = not self.show_gt
        elif event.key == "m":
            self.show_maps = not self.show_maps

    def maybe_update(self, sim_time: float):
        if sim_time - self.last_draw < 1.0 / self.vis_hz:
            return
        self.last_draw = sim_time

        self._draw_field()
        self._draw_status()
        self._draw_hardware()

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def _draw_field(self):
        ax = self.ax_field
        ax.clear()

        world = self.sim.world
        length = world.length
        width = world.width

        ax.set_xlim(0, length)
        ax.set_ylim(0, width)
        ax.set_aspect("equal")
        ax.set_title(f"Field {length:.0f} x {width:.0f} m | t={self.sim.sim_time:.1f}s")

        # Zones
        ax.add_patch(Rectangle((0, 0), world.start_len, width, color="lime", alpha=0.15))
        ax.add_patch(Rectangle((length - world.exit_len, 0), world.exit_len, width, color="cyan", alpha=0.15))
        ax.text(world.start_len / 2, width / 2, "START", ha="center", va="center", fontsize=8)
        ax.text(length - world.exit_len / 2, width / 2, "EXIT", ha="center", va="center", fontsize=8)

        display_drone = self.sim.get_display_drone()

        # Explored map
        if self.show_maps and display_drone is not None:
            grid = display_drone.fused_map.grid
            ax.imshow(
                grid.explored.astype(float),
                origin="lower",
                extent=(0, length, 0, width),
                cmap="Greens",
                alpha=0.18,
                vmin=0,
                vmax=1,
            )

        # Obstacles
        for obs in world.obstacles:
            ax.add_patch(Circle((obs.x, obs.y), obs.radius, color="dimgray", alpha=0.65))

        # Ground truth mines
        if self.show_gt:
            for mine in world.mines:
                ax.add_patch(Circle((mine.x, mine.y), mine.radius, color="red", alpha=0.35))
                ax.add_patch(Circle((mine.x, mine.y), mine.radius + 1.0, fill=False, color="red", linestyle=":", alpha=0.25))

        # Fused mines from representative drone
        if display_drone is not None:
            for mine in display_drone.fused_map.mines.mines.values():
                ax.add_patch(Circle((mine.x, mine.y), mine.radius, color="orange", alpha=0.75))
                ax.add_patch(Circle((mine.x, mine.y), mine.radius + 1.0, fill=False, color="orangered", linestyle="--", alpha=0.35))

            # Safe path
            if display_drone.path:
                xs = [p[0] for p in display_drone.path]
                ys = [p[1] for p in display_drone.path]
                ax.plot(xs, ys, color="lime", linewidth=2.0, alpha=0.8, label="safe path")

        # Human
        ax.plot(world.human.x, world.human.y, marker="o", color="magenta", markersize=8, label="human")

        # Communication links
        for i, d1 in enumerate(self.sim.drones):
            for j, d2 in enumerate(self.sim.drones):
                if j <= i:
                    continue
                if abs(d1.telemetry.get("time", -999) - d2.telemetry.get("time", -999)) < 1.0:
                    p1 = d1.telemetry.get("pos", None)
                    p2 = d2.telemetry.get("pos", None)
                    if p1 is not None and p2 is not None:
                        q = min(d1.link_quality, d2.link_quality)
                        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="skyblue", alpha=0.2 + 0.6 * q, linewidth=1.0)

        # Drones
        for i, drone in enumerate(self.sim.drones):
            if "pos" not in drone.telemetry:
                continue

            est = drone.telemetry["pos"]
            color = DRONE_COLORS[i % 3]

            # Estimated trajectory
            if drone.traj_est:
                tx = [p[1] for p in drone.traj_est]
                ty = [p[2] for p in drone.traj_est]
                ax.plot(tx, ty, color=color, alpha=0.25, linewidth=1.0)

            # Estimated position
            ax.plot(est[0], est[1], marker="^", color=color, markersize=10)
            ax.text(est[0] + 0.3, est[1] + 0.3, drone.id, fontsize=8, color=color)

            # Ground truth overlay
            if self.show_gt:
                truth = self.sim.plants[i].get_truth()
                ax.plot(truth.pos[0], truth.pos[1], marker="x", color=color, alpha=0.7)

        ax.legend(loc="upper left", fontsize=7)

    def _draw_status(self):
        ax = self.ax_status
        ax.clear()
        ax.axis("off")

        lines = []
        lines.append("DRONE STATUS")
        lines.append("=" * 55)

        for d in self.sim.drones:
            t = d.telemetry
            if not t:
                continue

            lines.append("")
            lines.append(f"{t['id']}")
            lines.append(f"  state: {t['mission_state']} | task: {t['task']}")
            lines.append(
                f"  pos: ({t['pos'][0]:6.2f}, {t['pos'][1]:5.2f}) alt: {t['alt']:5.2f} m"
            )
            lines.append(f"  vel: {t['speed']:4.2f} m/s heading: {np.degrees(t['heading']):6.1f} deg")
            lines.append(f"  battery: {t['battery_pct']:5.1f}%  comm: {t['comm_quality']:4.2f}")
            lines.append(f"  CPU: {t['cpu_pct']:5.1f}% RAM: {t['ram_pct']:5.1f}% T: {t['temp_c']:5.1f}C")
            lines.append(f"  mines: {t['mines_detected']} unique: {t['unique_mines_contributed']}")
            lines.append(f"  scanned: {t['scanned_area_pct']:5.1f}% loc_unc: {t['loc_uncertainty_m']:4.2f} m")
            lines.append(f"  min clearance: {t['min_mine_clearance_m']:5.2f} m")
            lines.append(f"  formation error: {t['formation_error_m']:5.2f} m")

        ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=7, family="monospace")

    def _draw_hardware(self):
        ax = self.ax_hw
        ax.clear()
        ax.axis("off")

        txt = self.sim.hardware.text_report()
        ax.text(0.0, 1.0, txt, va="top", ha="left", fontsize=5.2, family="monospace")