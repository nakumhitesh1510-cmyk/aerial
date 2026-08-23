from pathlib import Path
import numpy as np
import yaml

from swarm_sim.scenarios.environment import World
from swarm_sim.mapping.maps import FusedMap
from swarm_sim.swarm.messages import HeartbeatMessage, MessageFilter
from swarm_sim.mission.manager import MissionManager
from swarm_sim.hardware.hardware_db import HardwareManifest


ROOT = Path(__file__).resolve().parents[1]


def load_cfg():
    with open(ROOT / "config" / "default.yaml", "r") as f:
        return yaml.safe_load(f)


def test_world_generation():
    cfg = load_cfg()
    world = World(cfg, seed=123)

    assert len(world.mines) == int(cfg["mines"]["count"])

    surface = sum(1 for m in world.mines if not m.buried)
    buried = sum(1 for m in world.mines if m.buried)

    expected_surface = int(round(cfg["mines"]["count"] * cfg["mines"]["surface_fraction"]))
    assert surface == expected_surface
    assert buried == cfg["mines"]["count"] - expected_surface


def test_duplicate_mine_merge():
    cfg = load_cfg()
    fm = FusedMap(cfg)

    is_new1, uid1, mine1, updated1 = fm.add_mine(
        x=10.0,
        y=5.0,
        radius=0.12,
        confidence=0.8,
        classification="MINE",
        src="DRONE_1",
        timestamp=1.0,
        buried=False,
    )

    is_new2, uid2, mine2, updated2 = fm.add_mine(
        x=10.2,
        y=5.1,
        radius=0.14,
        confidence=0.7,
        classification="MINE",
        src="DRONE_2",
        timestamp=2.0,
        buried=False,
    )

    assert is_new1 is True
    assert is_new2 is False
    assert uid1 == uid2
    assert len(fm.mines.mines) == 1

    assert fm.mines.unique_count("DRONE_1") == 1
    assert fm.mines.unique_count("DRONE_2") == 0


def test_message_filter_rejects_stale_and_duplicate():
    filt = MessageFilter(max_stale_s=1.0)

    m1 = HeartbeatMessage(src="DRONE_1", time=10.0, seq=1)
    assert filt.accept(m1, now=10.2) is True

    # Duplicate / old sequence rejected
    m2 = HeartbeatMessage(src="DRONE_1", time=10.1, seq=1)
    assert filt.accept(m2, now=10.3) is False

    # Stale rejected
    m3 = HeartbeatMessage(src="DRONE_1", time=10.0, seq=2)
    assert filt.accept(m3, now=12.0) is False


def test_mission_boot_to_self_test():
    cfg = load_cfg()
    mm = MissionManager("DRONE_1", 0, cfg)

    class Est:
        pos = np.array([0, 0, 0])

    class FakeMap:
        def explored_fraction(self):
            return 0.0

    class FakeAllocator:
        pass

    mm.update(
        t=0.0,
        est_state=Est(),
        fused_map=FakeMap(),
        allocator=FakeAllocator(),
        battery_pct=100.0,
        rc_kill=False,
        human_seen=False,
        formation_error=999.0,
        explored_pct=0.0,
        new_mines=0,
        path_version=0,
    )

    assert mm.fsm.state.name == "BOOT"

    mm.update(
        t=1.0,
        est_state=Est(),
        fused_map=FakeMap(),
        allocator=FakeAllocator(),
        battery_pct=100.0,
        rc_kill=False,
        human_seen=False,
        formation_error=999.0,
        explored_pct=0.0,
        new_mines=0,
        path_version=0,
    )

    assert mm.fsm.state.name in {"SELF_TEST", "ARM_CHECK"}


def test_hardware_unknown_and_rc_emergency_only():
    hw = HardwareManifest.from_yaml(ROOT / "config" / "hardware.yaml")

    auw, missing = hw.auw_g()
    assert auw is None
    assert len(missing) > 0

    warns = hw.warnings()
    assert any("FlySky" in w or "receiver" in w.lower() for w in warns)


def test_no_gps_in_localization_or_planner():
    loc = (ROOT / "swarm_sim" / "localization" / "ekf.py").read_text().lower()
    plan = (ROOT / "swarm_sim" / "planning" / "planner.py").read_text().lower()

    assert "gps" not in loc
    assert "gnss" not in loc
    assert "gps" not in plan
    assert "gnss" not in plan