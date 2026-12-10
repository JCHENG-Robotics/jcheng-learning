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
requires the quality report to mark the dataset `usable_for_training`. It
orders episodes by a SHA-256 derived from the dataset root digest and episode
ID, then takes the requested number of episodes. It records each sampled
episode's digest from that report. The same dataset and sampling parameters
give the same sample. Choose an integer sample size from one to the number of
episodes and an integer failure limit from 0 to 100 before reviewing. Keep
the exact bytes of `plan.json` for the next steps.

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
episode selection.

The CLI workflow runs locally and needs only the native files, review JSON and
the writer dependency for export. Reviewer pseudonyms are self-reported, and
physical capture validity requires separate evidence. The formal training
command applies its own dataset, source and split requirements. [Training admission](../README.md#quick-start)
