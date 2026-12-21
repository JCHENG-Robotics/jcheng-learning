# Offline dataset quality control

Use `jcheng-dataset qc` to plan an episode sample from a native dataset, record
local review results, and select reviewed episodes for LeRobot export. Keep the
plan, reviews, decision and export outside the native dataset root. The original
dataset supplies the evidence for each step. [Native format and integrity](DATA.md)

## Create a plan

The following example creates a synthetic dataset and includes both episodes in
the sample. For an existing dataset, set `dataset` to its native dataset root.

```bash
qc_dir=$(mktemp -d "${TMPDIR:-/tmp}/jcheng-qc.XXXXXX")
uv run jcheng-dataset synth --profile armpi_ultra --out "$qc_dir/native" \
  --episodes 2 --frames 8 --fps 10 --seed 0 --image-size 64x48
dataset="$qc_dir/native/synthetic-armpi_ultra-00000000"

uv run jcheng-dataset qc plan "$dataset" \
  --sample-size 2 --max-failure-percent 50 --out "$qc_dir/plan.json"
```

The plan runs the existing automatic checks against the entire native root and
requires the quality report to mark the dataset `usable_for_qc`. `usable_for_qc`
is true when there are no structural errors and the only inconclusive check is
`DQ-P07` (truth-measurement independence). A state-derived own-real dataset can
therefore enter QC review and export while `usable_for_training` remains false
and `DQ-P07` remains inconclusive; formal training admission is unchanged.
It orders episodes by a SHA-256 derived from the dataset root digest and episode
ID, then takes the requested number of episodes. It records each sampled
episode's digest from that report. The same dataset and sampling parameters
give the same sample. Choose an integer sample size from one to the number of
episodes and an integer failure limit from 0 to 100 before reviewing. Keep
the exact bytes of `plan.json` for the next steps.

## Bridge Studio batch reviews

When a batch was reviewed in Studio, convert its read-only review snapshot into
Learning review receipts instead of retyping verdicts. The bridge requires a
frozen `qc plan`, the Studio snapshot and an explicit one-to-one episode map
derived from import evidence. The map schema is
`jcheng.studio-episode-map.v1`:

```json
{
  "schema": "jcheng.studio-episode-map.v1",
  "dataset": "share38:source:task",
  "snapshot_sha256": "<snapshot content digest>",
  "episodes": [
    {
      "episode_id": "ep_0000",
      "episode_digest": "<plan sample episode digest>",
      "studio_episode": 0,
      "source_batch": "src-1",
      "source_episode": 10,
      "fingerprint": "<64 hex>",
      "review_task": 10,
      "review_version": 1
    }
  ]
}
```

`review_task` and `review_version` in the map are optional, but when present
they must match the snapshot's current task version. The bridge verifies the
snapshot digest, the canonical plan bytes and `plan_sha256`, every mapped
identity, the plan sample digest, and one-to-one uniqueness. Stale versions,
changed sources, missing/duplicate mappings, digest mismatches and a batch
whose Learning evidence is not current and qualified block conversion: no
reviews file is written and the report lists stable blocker codes.

```bash
uv run jcheng-dataset qc bridge \
  --snapshot "$qc_dir/studio-snapshot.json" \
  --plan "$qc_dir/plan.json" \
  --mapping "$qc_dir/episode-map.json" \
  --out "$qc_dir/reviews.json" \
  --report "$qc_dir/bridge.json"
```

Only explicit current `pass`/`fail` conclusions are converted. Reviewer names
are replaced with stable pseudonyms (`studio-<16 hex>`) in the reviews file;
the report keeps the original task, version, verdict, reviewer, timestamp and
snapshot/plan/mapping digests for traceability. Unreviewed, queued, pending or
reconsideration-in-progress samples stay absent from `reviews` (their report
row gives the reason), so `qc decide` returns `pending_reviews` instead of a
fabricated verdict. The report always records the bridge outcome, counts and
blockers; a blocked run exits non-zero and leaves `--out` unwritten.

## Record and evaluate reviews

Inspect each episode listed in the plan against your task's acceptance
criteria. Record one `pass` or `fail` per sampled episode with a local reviewer
pseudonym. Each review is a local declaration. In this example, the two
synthetic reviews illustrate the file format and the 50% threshold.

```bash
plan_sha256="sha256:$(sha256sum "$qc_dir/plan.json" | cut -d ' ' -f 1)"
cat > "$qc_dir/reviews.json" <<EOF
{
  "schema": "jcheng.dataset-qc-reviews.v1",
  "plan_sha256": "$plan_sha256",
  "reviews": [
    {"episode_id": "ep_0000", "verdict": "pass", "reviewer": "reviewer-a"},
    {"episode_id": "ep_0001", "verdict": "fail", "reviewer": "reviewer-b"}
  ]
}
EOF

uv run jcheng-dataset qc decide "$dataset" \
  --plan "$qc_dir/plan.json" --reviews "$qc_dir/reviews.json" \
  --out "$qc_dir/decision.json"
```

`qc decide` revalidates the native dataset and checks the plan and reviews
against it. A review for an episode outside the sample or a duplicate episode
review is invalid. The decision records one of these states.

| State | Exit code | Meaning |
| --- | --- | --- |
| `pending_reviews` | `4` | At least one sampled episode still needs a review. |
| `rejected` | `1` | The complete sample exceeds the failure limit, or no sampled episode passed. |
| `approved` | `0` | All sampled episodes have a review, the failure percentage is at or below the limit, and at least one episode passed. |

One failure out of two reviews is exactly 50%. This example produces
`approved` with `ep_0000` selected. The threshold controls the batch decision.
Episode selection still requires a `pass` verdict for each selected episode.
The plan and decision commands create new files. When reviews change or a
pending sample is completed, write the next decision to a new path.

## Export the reviewed selection

Use the existing LeRobot extra and export command.

```bash
uv run --extra lerobot jcheng-dataset convert "$dataset" \
  --qc-selection "$qc_dir/decision.json" --mode images \
  --out "$qc_dir/lerobot-export"
```

Conversion checks the automatic report, native root digest, planned sample and
review-derived selection again before opening the writer. The existing writer
reads frames only for episodes with an explicit `pass`. The export's
`jcheng/export.json` records `qc_selection_sha256`, the `sha256:`-prefixed
digest of the exact decision file passed to `--qc-selection`. Its
`jcheng/quality.json` reuses the automatic report computed during decision
verification. The automatic check covers the whole dataset, including
unsampled episodes. For a QC export, the decision file is the sole source of
episode selection. The export also writes `jcheng/episode-map.jsonl`, one row
per exported frame with `output_episode_index`, `output_frame_index`,
`episode_id`, `native_frame_index`, optional `source_index` /
`source_frame_index` / `t_ns`, and `source_map` when the native episode keeps a
`source_frames.jsonl` sidecar; `export.json` records its row count and digest.
For traceability the export record also states `truth_source`,
`independent_measurement`, `training_admission` (`qualified` / `pending`) and
`qc_admission` (`qualified` / `qc_only`). A state-derived QC-only export keeps
`truth_source=source_dataset`, `independent_measurement=false`,
`training_admission=pending` and `qc_admission=qc_only`; it never implies
independent measurement or training qualification.

The CLI workflow runs locally and needs only the native files, review JSON and
the writer dependency for export. Reviewer pseudonyms are self-reported, and
physical capture validity requires separate evidence. The formal training
command applies its own dataset, source and split requirements. [Training admission](../README.md#quick-start)
