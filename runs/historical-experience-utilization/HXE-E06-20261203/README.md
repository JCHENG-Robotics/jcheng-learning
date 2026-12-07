# HXE-E06-20261203 — third 3-class session protocol

Offline protocol and tooling only. **No robot motion, no capture and no hardware
access in this run.** Execution requires a separate, explicit per-session
operator authorization.

## What this is

The E02-E05 identity chain is still based on 0826 <-> 0902 plus the 2-class 0818
diagnostic. E06 defines the third 3-class session that would separate session
shift from session-pair idiosyncrasy and validate the centre50 + 1/5-shot
calibration recipe.

## Start here

- [THIRD_SESSION_PROTOCOL.md](THIRD_SESSION_PROTOCOL.md)
- [templates/session_manifest.example.yaml](templates/session_manifest.example.yaml)
- [scripts/hxe_e06_session_check.py](scripts/hxe_e06_session_check.py)
- [data/session_check_examples.json](data/session_check_examples.json)

## Session in one table

| item | requirement |
|---|---|
| SKUs | BE WTR / Coca-Cola / Sprite |
| episodes | 60 per class (180 total), 20-30 s each |
| calibration | 5 episodes per class, disjoint from the test set |
| hard subset | 10/class distractor, 5/class partial occlusion |
| cameras | front + wrist_right + wrist_left, 640x480, 25-30 Hz |
| state/action | 16-D JCR-MMR-002-compatible |
| acceptance | zero-shot >=0.80, 5-shot >=0.95, flagged <=10% |

## Checker evidence

`scripts/hxe_e06_session_check.py` was run on the existing sessions:

| session | result | why |
|---|---|---|
| 0902 | exit 0 | 3 classes, 226 episodes, all cameras, 25 Hz |
| 0826 | exit 0 | 3 classes + lemon tea, 181 episodes, all cameras, 25 Hz |
| 0818 | exit 1 | BE WTR 0 episodes (2-class only) — expected |

## Boundary

This is a capture protocol, not a capture. It does not test action control,
closed-loop success or production readiness. Every real-robot motion needs
separate, explicit, per-session operator authorization; follow the workspace
hardware workflow. Raw data, caches and weights stay outside the repository.
