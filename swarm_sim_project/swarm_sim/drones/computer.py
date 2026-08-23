from __future__ import annotations

from swarm_sim.utils.math_utils import clamp


class CompanionComputer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cpu_pct = 5.0
        self.ram_pct = 18.0
        self.temp_c = 32.0
        self.storage_mb = 0.0

    def update(self, dt: float, workload_pct: float, power_w: float):
        target_cpu = clamp(workload_pct, 0.0, 100.0)
        self.cpu_pct = 0.80 * self.cpu_pct + 0.20 * target_cpu
        self.ram_pct = clamp(18.0 + 0.25 * self.cpu_pct, 0.0, 95.0)

        ambient = 25.0
        heat_in = 0.30 * power_w
        cooling = 0.08 * (self.temp_c - ambient)
        self.temp_c += (heat_in - cooling) * dt
        self.temp_c = clamp(self.temp_c, ambient, 95.0)

        self.storage_mb += 0.03 * dt


class BatteryModel:
    def __init__(self, voltage: float = 14.8, capacity_mah: float = 1800.0):
        self.voltage = float(voltage)
        self.capacity_mah = float(capacity_mah)
        self.wh_full = self.voltage * self.capacity_mah / 1000.0
        self.wh_remaining = self.wh_full

    def percent(self) -> float:
        return float(100.0 * self.wh_remaining / self.wh_full)

    def discharge(self, power_w: float, dt: float):
        energy_wh = power_w * dt / 3600.0
        self.wh_remaining = max(0.0, self.wh_remaining - energy_wh)