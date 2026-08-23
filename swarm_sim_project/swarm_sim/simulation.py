from __future__ import annotations

import time
from pathlib import Path
import yaml
import numpy as np

from swarm_sim.hardware.hardware_db import HardwareManifest
from swarm_sim.scenarios.environment import World
from swarm_sim.communication.network import SimulatedWirelessNetwork
from swarm_sim.physics.dynamics import DronePlant
from swarm_sim.drones.drone import Drone
from swarm_sim.evaluation.metrics import MetricsCollector


class Simulation:
    def __init__(
        self,
        config_path: Path,
        hardware_path: Path,
        seed: int | None = None,
        headless: bool | None = None,
        time_scale: float | None = None,
    ):
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        if seed is not None:
            self.cfg["simulation"]["seed"] = int(seed)
        if headless is not None:
            self.cfg["simulation"]["headless"] = bool(headless)
        if time_scale is not None:
            self.cfg["simulation"]["time_scale"] = float(time_scale)

        self.seed = int(self.cfg["simulation"]["seed"])
        self.headless = bool(self.cfg["simulation"]["headless"])
        self.time_scale = float(self.cfg["simulation"]["time_scale"])

        self.hardware = HardwareManifest.from_yaml(hardware_path)
        self.world = World(self.cfg, seed=self.seed)
        self.network = SimulatedWirelessNetwork(self.cfg, seed=self.seed + 777)

        self.sim_time = 0.0
        self.dt = float(self.cfg["simulation"]["dt"])

        self.plants = []
        self.drones = []

        ids = self.cfg["drones"]["ids"]
        assert len(ids) == 3, "Exactly three drones are required."

        width = float(self.cfg["field"]["width_m"])
        start_x = 2.0

        for i, drone_id in enumerate(ids):
            init_pos = np.array([start_x, width * (i + 1) / 4.0, 0.0], dtype=float)
            init_yaw = 0.0

            plant = DronePlant(init_pos, init_yaw, self.cfg, seed=self.seed + i)
            drone = Drone(
                drone_id=drone_id,
                index=i,
                cfg=self.cfg,
                hardware=self.hardware,
                init_pos=init_pos,
                init_yaw=init_yaw,
                seed=self.seed + 10 * i,
            )

            self.plants.append(plant)
            self.drones.append(drone)
            self.network.register(drone_id)

        self.metrics = MetricsCollector(self.cfg, self.world, self.hardware)

        self.dashboard = None
        if not self.headless:
            from swarm_sim.visualization.dashboard import SimulationDashboard
            self.dashboard = SimulationDashboard(self, self.cfg)

    def get_display_drone(self):
        # Use the drone with the largest fused mine map for display.
        best = None
        best_count = -1
        for d in self.drones:
            c = len(d.fused_map.mines.mines)
            if c > best_count:
                best = d
                best_count = c
        return best

    def step(self):
        # Deliver pending messages.
        deliveries = self.network.update(self.sim_time)
        for drone in self.drones:
            drone.process_delivered(deliveries.get(drone.id, []), self.sim_time)

        # Onboard autonomy produces commands.
        cmds = []
        for drone, plant in zip(self.drones, self.plants):
            truth = plant.get_truth()
            cmd = drone.update(self.sim_time, self.dt, truth, self.world, self.network)
            cmds.append(cmd)

        # Plant / world evolution.
        wind = self.world.wind(self.sim_time)
        for plant, cmd in zip(self.plants, cmds):
            plant.step(self.dt, cmd, wind)

        self.world.step_human(self.sim_time, self.dt)

        # Evaluation only.
        self.metrics.update(self.sim_time, self.drones, self.plants, self.world, self.network)

        self.sim_time += self.dt

    def _all_done(self) -> bool:
        if self.sim_time >= float(self.cfg["simulation"]["duration_s"]):
            return True

        terminal = {"DISARM", "EMERGENCY_TERMINATION"}
        return all(d.mission.fsm.state.name in terminal for d in self.drones)
    def run(self):
        last_print = 0.0

        while not self._all_done():
            self.step()

            if self.headless and self.sim_time - last_print >= 5.0:
                states = ", ".join(d.mission.fsm.state.name for d in self.drones)
                print(f"[SIM] t={self.sim_time:6.1f}s | {states}")
                last_print = self.sim_time

            if self.dashboard is not None:
                self.dashboard.maybe_update(self.sim_time)

            if not self.headless and self.time_scale > 0:
                time.sleep(self.dt / self.time_scale)
    
    def report(self):
        txt = self.metrics.finalize(self.drones, self.network, self.sim_time)
        print(txt)

        warns = self.hardware.warnings()
        if warns:
            print("\nHARDWARE WARNINGS:")
            for w in warns:
                print(f"  ! {w}")