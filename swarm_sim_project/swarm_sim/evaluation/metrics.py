from __future__ import annotations

from typing import List
import numpy as np

from swarm_sim.mapping.maps import MineMap


class MetricsCollector:
    def __init__(self, cfg: dict, world, hardware):
        self.cfg = cfg
        self.world = world
        self.hardware = hardware

        self.loc_err: List[float] = []
        self.min_clearances: List[float] = []
        self.collisions = 0
        self.path_lengths = [0.0, 0.0, 0.0]
        self.prev_truth = [None, None, None]
        self.prev_clearance = [1e9, 1e9, 1e9]
        self.formation_errors: List[float] = []
        self.last_log = -1e9

    def update(self, t: float, drones, plants, world, network):
        if t - self.last_log < 0.1:
            return
        self.last_log = t

        for i, (drone, plant) in enumerate(zip(drones, plants)):
            truth = plant.get_truth()
            est = drone.estimator.get_state()

            # Localization RMSE sample
            self.loc_err.append(float(np.linalg.norm(truth.pos[:2] - est.pos[:2])))

            # Path length
            if self.prev_truth[i] is not None:
                d = float(np.linalg.norm(truth.pos[:2] - self.prev_truth[i].pos[:2]))
                self.path_lengths[i] += d
            self.prev_truth[i] = truth

            # Mine clearance/collision against ground truth
            minc = 999.0
            for mine in world.mines:
                d = float(np.hypot(truth.pos[0] - mine.x, truth.pos[1] - mine.y)) - mine.radius
                if d < minc:
                    minc = d

            self.min_clearances.append(minc)
            if minc < 0.0 and self.prev_clearance[i] >= 0.0:
                self.collisions += 1
            self.prev_clearance[i] = minc

            # Formation error from telemetry
            if "formation_error_m" in drone.telemetry and drone.telemetry["formation_error_m"] < 900.0:
                self.formation_errors.append(float(drone.telemetry["formation_error_m"]))

    def _match_mines(self, drones):
        eval_map = MineMap()

        # Merge all drones' maps into an evaluation map.
        for drone in drones:
            for m in drone.fused_map.mines.mines.values():
                eval_map.add(
                    x=m.x,
                    y=m.y,
                    radius=m.radius,
                    confidence=m.confidence,
                    classification=m.classification,
                    src="EVAL",
                    timestamp=m.timestamp,
                    buried=m.buried,
                )

        truth_mines = self.world.mines
        matched_truth = set()
        tp = 0

        for est in eval_map.mines.values():
            best_i = None
            best_d = 1e9
            for i, tm in enumerate(truth_mines):
                if i in matched_truth:
                    continue
                d = float(np.hypot(est.x - tm.x, est.y - tm.y))
                thresh = max(1.0, est.radius + tm.radius)
                if d <= thresh and d < best_d:
                    best_d = d
                    best_i = i

            if best_i is not None:
                tp += 1
                matched_truth.add(best_i)

        fp = len(eval_map.mines) - tp
        fn = len(truth_mines) - len(matched_truth)

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, len(truth_mines))

        return precision, recall, fp, fn, len(eval_map.mines)

    def finalize(self, drones, network, sim_time: float):
        precision, recall, fp, fn, est_mine_count = self._match_mines(drones)

        rmse_loc = float(np.sqrt(np.mean(np.square(self.loc_err)))) if self.loc_err else 0.0
        min_clearance = float(np.min(self.min_clearances)) if self.min_clearances else 999.0
        avg_formation_err = float(np.mean(self.formation_errors)) if self.formation_errors else 999.0

        explored_pct = max(drone.fused_map.explored_fraction() for drone in drones)
        redundant_pct = float(np.mean([drone.fused_map.redundant_fraction() for drone in drones]))

        net = network.stats
        lat = float(np.mean(network.latencies)) if network.latencies else 0.0

        avg_cpu = float(np.mean([d.computer.cpu_pct for d in drones]))
        avg_ram = float(np.mean([d.computer.ram_pct for d in drones]))
        avg_temp = float(np.mean([d.computer.temp_c for d in drones]))

        success = (
            sim_time <= float(self.cfg["mission"]["max_time_s"])
            and self.collisions == 0
            and any(d.mission.fsm.state.name == "DISARM" for d in drones)
        )

        report = []
        report.append("=" * 80)
        report.append("FINAL MISSION EVALUATION")
        report.append("=" * 80)
        report.append(f"Simulation time: {sim_time:.1f} s")
        report.append(f"Mission success: {'YES' if success else 'NO'}")
        report.append("")
        report.append("PERCEPTION / MAP")
        report.append(f"  Estimated mines (merged): {est_mine_count}")
        report.append(f"  Precision: {precision:.3f}")
        report.append(f"  Recall: {recall:.3f}")
        report.append(f"  False positives: {fp}")
        report.append(f"  False negatives: {fn}")
        report.append(f"  Explored area: {100.0 * explored_pct:.2f}%")
        report.append(f"  Redundant scanning: {100.0 * redundant_pct:.2f}%")
        report.append("")
        report.append("LOCALIZATION / SAFETY")
        report.append(f"  Localization RMSE: {rmse_loc:.3f} m")
        report.append(f"  Minimum mine clearance: {min_clearance:.3f} m")
        report.append(f"  Collisions: {self.collisions}")
        report.append(f"  Avg formation error: {avg_formation_err:.3f} m")
        report.append("")
        report.append("PATH / FLIGHT")
        for i, d in enumerate(drones):
            report.append(f"  {d.id} path length: {self.path_lengths[i]:.2f} m")
        report.append("")
        report.append("COMMUNICATION")
        report.append(f"  Packets sent: {net['sent']}")
        report.append(f"  Delivered: {net['delivered']}")
        report.append(f"  Dropped loss: {net['dropped_loss']}")
        report.append(f"  Dropped bandwidth: {net['dropped_bandwidth']}")
        report.append(f"  Dropped dropout: {net['dropped_dropout']}")
        report.append(f"  Avg latency: {lat * 1000.0:.1f} ms")
        report.append("")
        report.append("COMPUTE / ENERGY")
        report.append(f"  Avg CPU: {avg_cpu:.1f}%")
        report.append(f"  Avg RAM: {avg_ram:.1f}%")
        report.append(f"  Avg temp: {avg_temp:.1f} C")
        for d in drones:
            report.append(f"  {d.id} battery remaining: {d.battery.percent():.1f}%")
        report.append("")
        report.append("HARDWARE / AUW")
        auw, missing = self.hardware.auw_g()
        if auw is None:
            report.append("  AUW: UNKNOWN (missing verified specs)")
        else:
            report.append(f"  AUW: {auw:.1f} g")
            report.append(f"  AUW limit: 750 g Â±10 g => {'PASS' if auw <= 760.0 else 'FAIL'}")
        report.append("=" * 80)

        return "\n".join(report)
