# HXE-E06 — third 3-class session capture protocol

> **Status: protocol only.** No robot motion, no capture and no hardware access
> in this run. Execution requires a separate, explicit per-session operator
> authorization and the workspace hardware workflow.

## 1. Why

E02-E05 established a label-centric product-identity pipeline:

- active right wrist, near-grasp frames;
- **centre 50% crop**;
- frozen ImageNet ResNet18 + balanced linear/prototype;
- 1-5 shot calibration for a new session;
- target-visibility gate.

The evidence is still only 0826 <-> 0902, plus the 2-class 0818 diagnostic.
A third 3-class session is needed to separate "session shift" from
"session-pair idiosyncrasy" and to validate the calibration recipe.

## 2. Session design

| item | requirement |
|---|---|
| SKUs | BE WTR (clear), Coca-Cola (red), Sprite (green); lemon tea optional as an unknown/negative class |
| episodes | **60 per class** (180 total), each 20-30 s; ~75-90 min teleop |
| calibration reserve | **5 episodes per class** (15 total), disjoint from the test set |
| test set | 55 episodes per class (165 total) |
| hard subset | 10 episodes/class with a distractor product in front or adjacent; 5 episodes/class with partial target occlusion |
| placement | randomise shelf slot (left/centre/right), depth (front/back) and yaw; record the layout per episode |
| cameras | front + wrist_right + wrist_left, 640x480, 25-30 Hz; same mount as 0826/0902 |
| state/action | 16-D JCR-MMR-002-compatible state/action; do not change the schema |
| labels | per-episode task string + SKU + layout + occlusion flag; no per-frame effort |
| session id | `jcr-mmr-002-YYYYMMDD-<slug>`; operator; date; camera serials; lighting notes |

Do **not** reuse the 0826/0902 object instances if a new physical instance is
available; note the instance IDs in the manifest either way.

## 3. Target-visibility gate

Run the E04 colour audit on the captured 50-90% wrist frames:

- Sprite: green fraction; Coca-Cola: red fraction; BE WTR: manual spot check.
- Flag an episode if the target colour is visible in <50% of frames or the
  other colour dominates in >30%.
- Exclude flagged episodes from the main test; report them separately.
- Acceptance: flagged rate <=10% for Sprite/Coca-Cola; BE WTR manual
  visibility >=90%.

## 4. Acceptance criteria

Evaluate with the exact E05 pipeline (centre50, frozen ResNet18, balanced
logistic regression; no tuning on the new session except the calibration split):

| metric | target |
|---|---|
| zero-shot macro-F1 (3-class, test set) | >= 0.80 |
| zero-shot per-class recall | >= 0.70 |
| 1-shot macro-F1 (5 episodes/class calibration) | >= 0.90 |
| 5-shot macro-F1 | >= 0.95 |
| 5-shot per-class recall | >= 0.85 |
| target-visibility flagged rate | <= 10% (Sprite/Coke) |

If the zero-shot gate passes but calibration does not improve it, report
saturation. If zero-shot fails, diagnose view/labels/instance shift before
changing the model. Do not scale ACT or add action-MAE training.

## 5. Capture checklist

Before:

- [ ] operator authorization recorded (session id, date, scope).
- [ ] hardware preflight and workspace hardware workflow followed.
- [ ] disk space for the raw LeRobot export and the image cache.
- [ ] camera serials, resolution and wrist mount recorded; lighting noted.
- [ ] object set and physical instance IDs recorded.
- [ ] layout card (slot/depth/yaw) prepared; distractor plan prepared.
- [ ] calibration episodes reserved and marked in the manifest.

During:

- [ ] every episode has the SKU, layout and occlusion flag.
- [ ] hard subset (distractor/occlusion) is actually captured, not just planned.
- [ ] no episode mixes two pick targets.

After:

- [ ] episode/frame counts per class meet the manifest.
- [ ] target-visibility audit run; flagged episodes listed.
- [ ] native import + SHA256SUMS; data stays outside the repository.
- [ ] centre50 zero-shot and 1/5-shot evaluation run.
- [ ] report and evidence committed; no raw data, weights or caches in git.

## 6. Safety and boundaries

- **Every real-robot motion needs separate, explicit, per-session operator
  authorization.** Never trigger capture or motion from CI, scripts or an
  unattended run.
- Follow `.github/docs/hardware-workflow.md`; do not restart the vendor
  container; the platform has no e-stop.
- The session is teleoperation capture, not a policy rollout. It does not test
  action control, closed-loop success or production readiness.
- Data is owner-authorized, no redistribution; raw data, caches and weights stay
  outside the repository.

## 7. Tooling

- `templates/session_manifest.example.yaml` — capture manifest.
- `scripts/hxe_e06_session_check.py` — offline count/camera/class check for a
  captured LeRobot v3 root; it does not move the robot.

Run the checker on the existing sessions to see the expected shape:

```bash
python scripts/hxe_e06_session_check.py --root "<data-root>/0902" --min-per-class 40
python scripts/hxe_e06_session_check.py --root "<data-root>/0826" --min-per-class 40
```
