# Integration — jcheng-learning

> Status: **Experimental** as of 2026-11-26. v0.2.0 has no runtime surface:
> no node is started, no topic is published and no lease is acquired.
> M1 adds the offline data plane only. The M3 contract below is planned.

## 1. Discovery and admission

The system reads `capability.yaml` and checks the admission fields. For
v0.2.0 it finds:

| Field | Value | Meaning |
|---|---|---|
| `name` | `jcheng-learning` | capability identity |
| `version` | `0.2.0` | must match `VERSION` |
| `contract.interfaces` | `>=0.5,<0.6` | pinned contract range |
| `contract.contract_hash` | `sha256:d2185f40…e972027` | must match the interfaces manifest |
| `safety.class` | `intent_source` | publishes intent only; no motion authority |
| `safety.scopes` | `[arm, gripper]` | proposed axes; the system still decides |
| `safety.requires_lease` | `true` | required by the schema; the node holds no lease, the system requires one for motion |
| `hardware_access` | `none` | hard boundary |
| `runtime` | domain 42; `/jcheng/intent/skill`; state + two camera relays | the node publishes intent and subscribes to observations |

The runtime surface is the intent publisher only. The system consumer
(`SkillIntake`) and the domain-42 relays are external; until they exist the
node's output is inert. The system must not derive motion authority from the
manifest.

## 2. Inputs owned by other layers

| Input | Owner | Used at | Note |
|---|---|---|---|
| Recorded episodes | system/perception capture | M1 (implemented) | exported native files; no device access here |
| Public LeRobot v3 datasets | Hugging Face / operator storage | M1 (implemented) | imported to the native store; units preserved |
| Camera, depth, TF streams | perception | M3 | advisory only; never reconstructed |
| Robot and safety state | system | M3 | read-only context for intent generation |

## 3. M3 intent surface

The Jazzy inference node publishes **skill intent**, not motion. The message
`jcheng_interfaces/msg/SkillIntent` and the topic `/jcheng/intent/skill` are
defined in `jcheng-interfaces` v0.5.0; the node lives in
`ros2_ws/src/jcheng_learning_inference`.

The ROS-free decision core
([docs/m3/00-PLAN.md](m3/00-PLAN.md)) verifies the artifact hash, refuses
stale, future or unmeasured observations, bounds the predicted chunk and returns
a proposal object. The node maps it to `SkillIntent` and publishes it at a
bounded rate; it holds no lease, loads the model only in the runtime adapter and
opens no device.

Contract-first checklist for M3:

1. ~~Add the skill-intent message to `jcheng-interfaces`; regenerate the
   manifest and bump the contract.~~ Done in v0.5.0.
2. ~~Update `capability.yaml` with explicit scopes, `max_rate_hz`,
   `deadman_ms` and a non-empty `runtime`.~~ Done (`intent_source`).
3. ~~Update this document and `docs/ARCHITECTURE.md`.~~ Done.
4. ~~Prove the mock path (L2): the system `SkillIntake` rejects intent without
   a lease, drops stale input and clamps limits.~~ Done 2026-11-30 on a local
   mock plant (16 intents → 85 bounded `JOINT_STEP`s, all `COMPLETED`; no
   stale refusal; clean node shutdown). The intake and relays live in
   `jcheng-system`/`jcheng-perception`; see
   `evidence/20261130_m3-closed-loop/`.
5. **Open:** only then request a supervised hardware session (L5), separately
   authorized.

What the system layer must do with learning intent:

- treat it as a proposal, never as a trajectory or a servo command;
- apply the control lease, deadman, joint/base limits and the stop latch;
- reject intent produced from stale or invalid observations;
- log the model artifact hash that produced the intent;
- never treat a policy output as a measurement or as a safety guarantee.

## 4. Lease and failure semantics (M3)

- The learning node holds no lease. The system admits an intent only while an
  authorized client holds a lease for every proposed axis; otherwise it drops
  the intent.
- Observation stream older than the agreed bound: emit no intent; the system's
  deadman stops motion.
- Model artifact hash mismatch, missing artifact or load failure: refuse to
  start; no fallback model.
- Internal error or exception: fail closed and stop publishing.
- Missing calibration or invalid TF: no intent that depends on them.
- The node never calls `ExecuteMotion`, never publishes `/cmd_vel` and never
  writes a device.

## 5. Security and operations

- No network listener, no gateway token and no SSH material in this
  repository or its runtime node.
- Model artifacts are read from `/opt/jcheng/models/` by hash; the node does
  not download them at runtime.
- The node joins only domain 42 at M3, with the system's RMW. It ships no DDS
  configuration of its own.
- Startup, restart and stop are the system layer's decision; this repository
  provides no systemd unit for the robot.

## 6. Verification

| Stage | Evidence |
|---|---|
| v0.1.0 admission | `python3 -m pytest -q tests`; `bash scripts/check_repo_gate.sh` |
| M1 dataset gate | `evidence/20261126_m1/`; 61 tests; synthetic/pusht/SO-101 records |
| M2 training | reproducible run record and hashed artifact |
| M3 core (ROS-free) | `tests/test_m3_inference_core.py`; `docs/m3/00-PLAN.md` |
| M3 Jazzy node | `ros2_ws/src/jcheng_learning_inference/test/test_node.py`; `ros-jazzy` CI; `docs/m3/01-NODE.md` |
| M3 mock closed loop | `evidence/20261130_m3-closed-loop/`; 85 `COMPLETED` `JOINT_STEP`s; not policy quality or hardware |
| M4 hardware | separately authorized L5 session with system limits active |

No hardware claim is valid before M4. Synthetic or mock results are never
reported as hardware validation.
