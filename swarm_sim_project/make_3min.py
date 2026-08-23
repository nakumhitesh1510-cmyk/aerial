import yaml
from pathlib import Path

cfg = yaml.safe_load(Path('config/default.yaml').read_text(encoding='utf-8'))

# 3-Minute (180 second) Total Mission Constraints
cfg['simulation']['duration_s'] = 190.0       # Stop simulation at 190s
cfg['mission']['max_time_s'] = 180.0          # Hard 3-minute competition limit

# Phase Timings (Must sum to < 180s)
cfg['formation']['hold_s'] = 30.0             # 30s formation hold
cfg['mission']['scout_duration_s'] = 90.0     # 90s to map the field
cfg['mission']['human_track_s'] = 15.0        # 15s human tracking
cfg['mission']['sync_interval_s'] = 3.0       # Sync faster

# Reduce mines so 3 drones can realistically map them in 90 seconds
cfg['mines']['count'] = 15

# Widen camera FOV slightly to ensure they cover the 15x60m field in time
cfg['camera']['fov_deg'] = 75.0

Path('config/3min_mission.yaml').write_text(
    yaml.safe_dump(cfg, sort_keys=False),
    encoding='utf-8'
)
print('Created config/3min_mission.yaml')
