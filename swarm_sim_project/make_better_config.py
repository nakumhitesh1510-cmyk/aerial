import yaml
from pathlib import Path

cfg = yaml.safe_load(Path("config/default.yaml").read_text(encoding="utf-8"))

cfg["simulation"]["duration_s"] = 260.0
cfg["simulation"]["dt"] = 0.03
cfg["simulation"]["headless"] = True

cfg["mines"]["count"] = 12

cfg["camera"]["mine_detection_probability"] = 0.90
cfg["camera"]["buried_cue_probability"] = 0.80
cfg["camera"]["false_positive_rate"] = 0.004

cfg["perception"]["min_confidence"] = 0.70

cfg["formation"]["hold_s"] = 10.0

cfg["mission"]["max_time_s"] = 240.0
cfg["mission"]["scout_duration_s"] = 60.0
cfg["mission"]["human_track_s"] = 5.0
cfg["mission"]["sync_interval_s"] = 5.0
cfg["mission"]["map_interval_s"] = 3.0

cfg["rates"]["state_hz"] = 33.0
cfg["rates"]["flow_hz"] = 16.0
cfg["rates"]["range_hz"] = 16.0
cfg["rates"]["camera_hz"] = 8.0
cfg["rates"]["mapping_hz"] = 4.0
cfg["rates"]["comms_hz"] = 4.0
cfg["rates"]["visualization_hz"] = 1.0

Path("config/better.yaml").write_text(
    yaml.safe_dump(cfg, sort_keys=False),
    encoding="utf-8"
)

print("Created config/better.yaml")
