# LeRobot v3 import and row mapping

## Migrating a recording

Use a fresh dataset ID and retain the prior directory and its checksum ledger.
Reimport from the upstream LeRobot files. The old PNG sequence alone cannot
restore omitted images, states, actions or timestamps. Use the video extra.

```bash
jcheng-dataset import "$SOURCE" --source-class own-real --profile piper_x \
  --out "$OUT" --dataset-id "$NEW_ID" --license "$DATA_LICENSE" \
  --operator-session-id "$SESSION" --authorization-ref "$AUTH_REF" \
  --source-history "$HISTORY" --image-workers 4
jcheng-dataset validate "$OUT/$NEW_ID" --workers 4 --report "$REPORT"
```

Store the report outside the dataset. The writer refuses an existing ID in
the output directory. A failed import may leave an unsealed directory. Only a
finalized store has a complete `SHA256SUMS`. PNG workers are optional, bounded
and drained before sealing. Validation workers process entire episodes and
merge their results in manifest order. Both options default to one.

PiPER own-real and legacy dual-arm import retain every selected row, even if all
cameras repeat. Existing scripts can still pass `--dedup-images`. It records
`legacy_dedup_requested` and leaves row selection unchanged. Explicit legacy
episode selection and startup trimming still apply. Repeated pixels remain
visible to DQ-I08. A warning warrants inspection of the source video.

## Reading an episode

Join `episodes/<id>/source_frames.jsonl` to `frames.jsonl` by `frame_index`.
The ledger covers both files. Indices are zero-based.

| Field | Meaning |
|---|---|
| `source_index` | Global LeRobot data row index |
| `source_episode_index`, `source_frame_index` | Source episode and row within that episode, before any explicit startup trim |
| `source_timestamp_s` | Original numeric value in the input Parquet timestamp column. This may already be a cleaned time grid |
| `physical_capture_ns` | Null when a physical acquisition clock is unavailable |
| `t_ns` | Derived episode start plus the rounded nanoseconds since the first selected source timestamp |
| `cameras.<key>.path`, `target_s` | Relative MP4 path and episode video window start plus the source timestamp |
| `cameras.<key>.pts`, `time_base` | Decoded presentation timestamp and its rational time base. File seconds equal PTS times numerator divided by denominator |
| `cameras.<key>.duplicate` | Exact decoded RGB equality against the preceding selected row for this camera. False on each episode's first row |

The native camera stamp follows the derived row clock. Agreement between
these fields provides no measure of physical synchronization. For the expected
constant-rate streams the decoder requires a PTS within half a nominal period
of the target. Missing or non-increasing PTS and overlapping source windows
fail import. No camera entries are emitted with images disabled.

## Evidence and labels

For PiPER, `measurements.jsonl` mirrors SI values derived from
`lerobot.observation.state`. Each row includes its source index, mixed units
(six radians and one metre), and `independent: false`. The manifest retains
`own-real` with `truth: unknown`, `truth_source: source_dataset` and
`clock_source: lerobot`. Validation reports DQ-P07 as inconclusive. Formal M2
still requires independently measured bus data. A source action has no
execution receipt by default. Legacy dual-arm command semantics are unchanged.

The earlier PiPER importer copied the same state into a record marked
`GetBusServoState`. Existing stores remain readable. The validation and M2
checks recognize state-derived import operations and decline to treat the bus
label as independent evidence: `truth_source=bus_read` requires per-episode
measurement records with a non-state source, `independent` not false and finite
`positions_rad` covering the episode span. Copied-state legacy samples and
state-derived new samples therefore do not qualify; a genuine independently
measured control sample does. Offline replay returns null for the state
comparison when no independent positions were compared. See
[ERRATA](ERRATA.md) for the corrected legacy M2 dataset.

Per-episode outcomes take precedence. A conflicting explicit outcome is
rejected. A fallback can supply an unknown outcome. Imported labels do not
establish independent review or a measured success rate. Source partitions
remain in `provenance.upstream.splits`.

The optional history JSON lives outside the source directory. Supply
`files_sha256` and a nonempty ordered `transformations` array. Compute the
digest over the sorted relative POSIX paths, appending each UTF-8 path and its
raw 32-byte SHA-256 in sequence, then prefix the aggregate hex with `sha256:`.
Each step includes `tool`, `version`, `operation`, `input` and `params`.
Use `at: null` for an unknown execution time. Record original session IDs,
excluded episodes, half-open crop intervals, camera renames, task changes
and label coverage where available. Parameter digests use sorted compact
JSON with ASCII escapes. The importer binds the history to the input bytes.
The caller must verify historical claims against the prior files. Without
a history file the earlier processing remains explicitly unavailable.

DQ-P03 verifies the internal row mapping, camera flags and derived measurements.
For a release review, separately decode the upstream media, reconcile each
source row with the output and verify calibration, action and review evidence.
