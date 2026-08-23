#!/usr/bin/env python3
import argparse
from pathlib import Path

from swarm_sim.simulation import Simulation


def parse_args():
    p = argparse.ArgumentParser(description="GPS-denied 3-drone swarm simulation")
    p.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    p.add_argument("--hardware", type=Path, default=Path("config/hardware.yaml"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--time-scale", type=float, default=None)
    return p.parse_args()


def main():
    args = parse_args()

    sim = Simulation(
        config_path=args.config,
        hardware_path=args.hardware,
        seed=args.seed,
        headless=args.headless,
        time_scale=args.time_scale,
    )

    sim.run()
    sim.report()


if __name__ == "__main__":
    main()