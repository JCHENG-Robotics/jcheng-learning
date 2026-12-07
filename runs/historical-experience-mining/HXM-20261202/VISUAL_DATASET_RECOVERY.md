# Visual dataset recovery and visual policy baseline

## 1. What actually exists

The native store was intentionally materialised without images, but the **raw
LeRobot v3 exports already contain the full visual corpus**:

| camera | files | hours |
|---|---|---|
| front | 58 | 6.417 |
| wrist_left | 47 | 6.417 |
| wrist_right | 50 | 6.417 |
| total | **155** | **19.252** |

Codec: AV1 (`libdav1d` decoder), 640x480, 25 fps, 30.0 GB.
All 155/155 headers decode; header frame counts and
durations equal the episode metadata exactly (e.g. `0813` file-000: 10,830
frames / 433.2 s == 10,830 / 433.2 s in `meta/episodes`).

### Episode coverage

| dataset | episodes | with video mapping all cameras | frames in video meta |
|---|---|---|---|
| jcr-mmr-002-20260812-dualarm-123 | 123 | 123 | 85337 |
| jcr-mmr-002-20260814-coke-17 | 17 | 17 | 12170 |
| jcr-mmr-002-20260815-dualarm-117 | 117 | 117 | 79176 |
| jcr-mmr-002-20260817-coke-29 | 29 | 29 | 17885 |
| jcr-mmr-002-20260818-coke-sprite-102 | 102 | 102 | 52076 |
| jcr-mmr-002-20260819-0826-cumulative-181 | 181 | 181 | 86972 |
| jcr-mmr-002-20260827-0828-bewtr-200 | 200 | 200 | 121531 |
| jcr-mmr-002-20260827-0831-cumulative-226 | 226 | 226 | 122399 |

Every episode in all 8 datasets has a video mapping for all three cameras. There
is no missing-camera episode and no corrupt container in the header sample.

## 2. Load verification

Every canonical dataset loads through `LeRobotDataset` with all three video
features and the 16-D state/action:

| dataset | frames | cameras | loadable |
|---|---|---|---|
| 0813-120-fix | 85337 | 3 | True |
| 0814-16 | 12170 | 3 | True |
| 0815 | 79176 | 3 | True |
| 0817 | 17885 | 3 | True |
| 0818 | 52076 | 3 | True |
| 0826 | 86972 | 3 | True |
| 0826-200 | 121531 | 3 | True |
| 0902 | 122399 | 3 | True |

`0813-40-raw` is a raw 40 MB subset without complete metadata and is not part of
the 8-dataset corpus; it was excluded, not silently accepted.

## 3. Why no PNG materialisation was needed

`LeRobotDataset(repo_id=..., root=<raw export>)` loads the data directly,
including the three video features, the 16-D state/action and the task string.
A sample returns `(3,480,640)` float tensors per camera and a 16-D action. The
30–40 h / hundreds-of-GB PNG path in the native importer is therefore **not**
on the critical path for visual learning.

## 4. Dataset card

| field | value |
|---|---|
| name | JCR-MMR-002 legacy dual-arm shelf-pick (raw LeRobot v3) |
| datasets | 8 (`0813-120-fix`, `0814-16`, `0815`, `0817`, `0818`, `0826`, `0826-200`, `0902`) |
| episodes / frames | 978 / 565,253 |
| observation | 3 cameras (front, wrist_left, wrist_right), 640x480 @25 fps |
| action/state | 16-D absolute joint targets; state is a command cache |
| tasks | 7 labels: generic dual-arm manipulation + Coca-Cola / Sprite / BE WTR / lemon tea shelf picks |
| truth | commanded; no measured joints, no outcome labels |
| licence | owner-authorized, no redistribution, local offline only |
| known issue | 1,508 source timestamp gaps in `0813-120-fix`; startup teleop frame dropped in the native import |
| split guidance | split by episode/session; adjacent retries are near-duplicates |


### ACT result (2500 steps, 34 episodes, 52 M parameters)

| split | samples | ACT MAE | state-copy MAE | ZOH MAE | CV MAE | ACT beats state copy | beats ZOH | beats CV |
|---|---|---|---|---|---|---|---|---|
| in-distribution (`0826-200` ep 40–49) | 120 | 0.0742 | 0.0164 | 0.0025 | 0.0010 | False | False | False |
| cross-session (`0902` ep 0–19) | 108 | 0.0941 | 0.0145 | 0.0022 | 0.0008 | False | False | False |

ACT is trained on 34 episodes of `0826-200` (2500 steps, batch 4, chunk 8,
52 M parameters, 3.1 GB VRAM) and evaluated on episodes it never saw and on a
different session. The state-copy baseline copies the command cache, which is
almost the label; ZOH/CV use past actions. ACT is **underfit at this budget** and
does not beat those baselines, so no visual-contribution conclusion is drawn.


## 5. Blockers and limits

- No task-success labels: visual policy evaluation is offline action MAE only.
- No closed-loop rollout in simulation or on hardware was run.
- The wrist cameras are the only task-relevant view for grasping; the front
  camera is a wide scene view.
- Cross-session visual degradation is expected and is measured, not hidden.
- SmolVLA was not attempted: the 6 GB laptop GPU is tight for a VLA policy and
  the corpus has no closed-loop task-success protocol; that is a blocked
  follow-up, not a negative result.

Figures: `figures/data/task_distribution.png`; data:
`data/visual_recovery.json`, `data/act_eval.json`.
