# KIC G1.2 evidence — image-level lineage

`image_dedup_audit.json` reproduces the importer's consecutive-frame duplicate
rule on the actual reference videos and checks the kept sequence against the
native dataset.

## Key result

- 26,127 raw → 25,541 kept; 586 dropped;
- 492 duplicate-state, 94 unique-state drops;
- 51/51 episode counts and state sequences match;
- one native top-camera PNG sample per episode matches decoded raw pixels;
- duplicate camera counts: top 381, left wrist 242. Each drop records its
  current and previous kept-frame hashes for both cameras;
- native timeline compression 19.53 s total, max 0.93 s per episode;
- 5 unique-state drops during gripper motion.

This is lineage/temporal evidence, not physical validation.

## Reproduce

```bash
# The video decoder belongs to the simulation repository's offline scripts.
cd jcheng-simulation/.worktrees/kic-g12-sim
PYTHONPATH=ros2_ws/src/jcheng_simulation_robots \
  python3 scripts/kic_image_dedup_audit.py \
  --raw /path/to/piper_20261129_085556_train \
  --native /path/to/own-real-piper_x-20261129-000004 \
  --out /path/to/jcheng-learning/evidence/20261208_kic_g12/image_dedup_audit.json
```

`SHA256SUMS` covers the README and audit JSON.
