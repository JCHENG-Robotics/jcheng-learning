# JCR-MMR-002 sealed-event 16-D mapping

B3 `lerobot-jcr-mmr-002` projects sealed JCR-MMR-002 events into LeRobot frames. This module
ports the pure 16-D part, without media, event-stream or dataset side effects.

## Event subset

```json
{
  "type": "robot_state",
  "left_arm":  {"joints": {"position": [7 floats]}},
  "right_arm": {"joints": {"position": [7 floats]}},
  "left_gripper":  {"opening": 0.0},
  "right_gripper": {"opening": 0.0},
  "command": {
    "left_arm":  {"joints": {"position": [7 floats]}},
    "right_arm": {"joints": {"position": [7 floats]}},
    "left_gripper":  {"opening": 0.0},
    "right_gripper": {"opening": 0.0}
  }
}
```

## API

`jcheng_learning.lerobot.jcr_mmr_002_events`:

- `state_values(event)` / `state_vector(event)` — arms + gripper openings.
- `action_values(event, fallback=...)` / `action_vector(...)` — command arms;
  gripper slots are taken from the command when present, otherwise from the
  previous frame's B3-field fallback (or 0.0).
- `event_to_frame(event, fallback_action=...)` — `(state, action)`.

Both vectors are returned in the ecosystem `jcr-mmr-002` order
`L7, LG, R7, RG`; event keys use the B3 field names
(`left_arm_joint_1.pos` ...). Missing joints, missing commands and non-finite
values are rejected.

## Sealed-episode projection

`load_sealed_episode(path)` reads `manifest.json` + `events.jsonl`.
`project_episode(episode, cameras=...)` then returns frames and a sidecar:

- `robot_state` events sorted by timestamp; state in the ecosystem order;
- the last admitted `command` (`accepted_domain_mask & 12`) is held between
  commands; invalid/missing command arms fall back to the previous action;
- the separate `teleop_hand_input` lane overrides gripper action slots;
- each frame carries the nearest media-reference metadata per camera
  (uri/sha256/skew; bytes are fetched separately);
- the sidecar records episode identity, state/action order, command
  `raw_action`/lifecycle and per-frame action sources.

No dataset write, no media decode, no event-stream consumption; B3
`datasets/jcr-mmr-002/conversion.py` remains a reference for the retryable conversion
job.

## Conversion pre-flight

`jcheng_learning.lerobot.jcr_mmr_002_conversion` prepares the retryable conversion
without writing anything:

- `validate_projection` — contiguous frame indices, monotonic timestamps,
  16-D finite state/action, a known action source and complete media
  references (sha256 required unless explicitly disabled);
- `projection_digest` — stable SHA-256 over frames + sidecar;
- `conversion_plan` — `conversion_id = sha256(episode_id, events_sha256,
  repo_id)`, manifest/events/projection hashes, feature names, frame count and
  duration, and unique media requirements with total bytes.

The same sealed episode converted to the same repository keeps the identity; a
changed event stream changes it. The dataset writer and retry record are still
outside this module.

## Media verification

`jcheng_learning.lerobot.jcr_mmr_002_media` verifies the referenced blobs before the
writer consumes them:

- `MediaFetcher` protocol; `LocalMediaFetcher` fetches plain paths or
  `file://` URIs (with an optional root for relative paths);
  `MappingMediaFetcher` is the in-memory test/dry-run fetcher;
  `CachingMediaFetcher` fetches each URI once for verify + attach;
- `collect_media_refs` deduplicates by sha256 (or uri when sha is empty);
- `verify_media` fetches each unique blob once, checks
  `content_size_bytes` and SHA-256, and returns `verified`/`bytes`/`refs`.

`write_sealed_episode(..., media_fetcher=...)` runs the verification before
writing and stores the report in the conversion record. With
`attach_media=True` each referenced image is decoded and attached to its
native frame; all required profile cameras must be present. The native
dataset is then image-capable and can use the existing native-to-LeRobot export
path. Without `attach_media` it stays state/action-only and bytes are merely
verified.

## Native writer + retry

`write_sealed_episode(sealed, projected, out=..., profile_id="jcr-mmr-002",
fps=25)` writes one projected episode into the native store:

- builds the conversion plan and writes `out/<dataset_id>` through
  `NativeDatasetWriter`;
- writes into `.<dataset_id>.partial-<uuid>` and atomically renames the
  finalized dataset into place;
- leaves `<dataset_id>.conversion.json` with `started`/`converted`/`failed`,
  `conversion_id`, `root_hash` and the plan;
- a converted target with a matching `conversion_id` and root hash is reused;
  failed/started records may retry; a target without a matching record is
  refused;
- before the first admitted command the projected action is zero (hold), which
  is outside the JCR-MMR-002 profile envelope; the writer uses the measured state as
  the effective pre-command action, while preserving teleop-hand gripper
  values;
- with `attach_media=True` the native frames carry the decoded camera images;
  otherwise the dataset is state/action-only.

## Boundary

- Extended body/neck/chassis fields are not part of the 16-D ecosystem profile;
  they are not mapped here.
- Media references, the JCR-MMR-002 event stream, episode sealing and the dataset
  conversion/retry job remain outside this module. B3 `datasets/jcr-mmr-002/conversion.py`
  is a reference, not imported code.
