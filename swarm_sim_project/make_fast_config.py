import yaml
from pathlib import Path

cfg = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))

# Fast smoke-test settings.
# Use config/default.yaml for full competition-style timing.

cfg["simulation"]["duration_s"] = 120.0
cfg["simulation"]["dt"] = 0.05
cfg["simulation"]["headless"] = True

# Quick test only.
# For competition validation, keep this at 40.
cfg["mines"]["count"] = 12

cfg["formation"]["hold_s"] = 5.0

cfg["mission"]["max_time_s"] = 100.0
cfg["mission"]["scout_duration_s"] = 20.0
cfg["mission"]["human_track_s"] = 3.0
cfg["mission"]["sync_interval_s"] = 2.0
cfg["mission"]["map_interval_s"] = 1.0

cfg["rates"]["state_hz"] = 20.0
cfg["rates"]["flow_hz"] = 10.0
cfg["rates"]["range_hz"] = 10.0
cfg["rates"]["camera_hz"] = 5.0
cfg["rates"]["mapping_hz"] = 2.0
cfg["rates"]["comms_hz"] = 2.0
cfg["rates"]["visualization_hz"] = 1.0

Path("config/fast.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False),
    encoding="utf-8"
)

print("Created config/fast.yaml")