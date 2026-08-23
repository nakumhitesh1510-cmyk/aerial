# GPS-Denied 3-Drone Swarm Simulator — Part 1

This repository implements a modular, onboard-centric simulation of exactly three autonomous drones operating in a 15 m x 60 m minefield environment.

## Core constraints enforced

- Exactly 3 drones.
- No GPS/GNSS.
- No external positioning.
- No ground-station control loop.
- FlySky receiver modeled only as emergency/termination interface.
- Each drone has its own:
  - state estimator
  - sensors
  - map
  - mission FSM
  - task allocation state
  - battery/compute/thermal state
  - communication state

## Part 1 demonstrated capabilities

- Three independent drones
- Autonomous takeoff
- Formation holding at 20 ft
- Distributed area survey
- Simulated camera/ToF/optical-flow/IMU/baro/mag sensing
- Local and fused mine mapping
- Duplicate mine suppression
- Communication loss/latency/bandwidth modeling
- Safe path generation via A*
- Dashboard visualization
- Metrics report

## Hardware specs

All unverified weights/powers are marked UNKNOWN in `config/hardware.yaml`.
Enter verified values from authoritative component links to obtain a numeric AUW.

## Run

```bash
python main.py --config config/default.yaml --hardware config/hardware.yaml
