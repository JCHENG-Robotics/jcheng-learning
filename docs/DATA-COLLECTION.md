# Data collection inventory

Status: **read-only record** (2026-12-07). Machine-readable source:
[`data-collection-inventory.v1.json`](data-collection-inventory.v1.json).
Operator view: `jcheng-studio` → `/data-collection`.

This page records the teleoperation corpora the ecosystem has collected and the
platform each one belongs to. It is a record, not a motion authority and not a
second dataset contract.

## Platforms

| Platform | Components | Hosts |
|---|---|---|
| `JCR-MMR-002` (dual AR5) | 2× `rokae.ar5l` / `rokae.ar5r` | ti5robot workstation, Orin (legacy corpus) |
| `JCR-MMR-003` (PiPER X dual-arm) | 2× `agilex.piper-x`, 2× `agilex.agx-gripper` | JCR-EDGE-001 (Thor), JCR-EDGE-002 (ums-piper) |
| `JCR-MMR-001` (ArmPi Ultra) | arm + gripper + chassis | Raspberry Pi 5 |

## Corpora

| Corpus | Platform | Scene | Datasets | Episodes | Frames |
|---|---|---|---|---:|---:|
| A17 legacy dual-arm | JCR-MMR-002 | shelf pick / early dual-arm | 8 | 995 listed (978 unique) | 565k |
| A18 operator corpus | JCR-MMR-002 | shelf pick + cookie handover | 5 | 468 | 295,831 |
| A19 new capture 0806–0815 | JCR-MMR-002 | shelf pick | 6 | 360 | 137,722 |
| ums-piper LeRobot | JCR-MMR-003 | table tidy / handover | 8 | 494 | 323,580 |
| own-real PiPER X | JCR-MMR-003 | table tidy | 1 | 51 | 26,127 |
| DAgger rollouts | JCR-MMR-003 | table tidy | 4 | 38 | 23,689 |

Totals: **32 datasets, 2,406 episodes listed, 1,384,495 frames**; unique
estimate **2,389 episodes / 1,373,180 frames**. 16 datasets are available on
this machine; the rest are on external storage or were never imported locally.

## Scenes and tasks

- **Shelf pick** (`JCR-MMR-002`): take a 500 ml Coca-Cola / Sprite / BE WTR /
  Fanta bottle or a 250 ml Vita Lemon Tea carton from the shelf. Three cameras:
  `front`, `wrist_left`, `wrist_right`.
- **Cookie handover** (`JCR-MMR-002`, dataset `jcr-mmr-002-20261109-cookie-22`):
  left arm picks a cookie package from the tabletop, hands it to the right arm,
  right arm places it in the blue box. 16-dim state/action (7 joints per arm),
  i.e. AR5 kinematics.
- **Table tidy / handover** (`JCR-MMR-003`): the bimanual `bi_piper_follower`
  sets (`1119`, `1123-50`, `1124-100`) and the single-arm
  `piper_follower_fb` sets. The task label is the coarse `整理桌面`; item and
  sub-task granularity needs per-episode review.
- **Early dual-arm** (`JCR-MMR-002`): only labelled `dual arm manipulation`,
  not split by item or sub-task.

## Boundaries

- Episode/frame counts come from the import ledgers. Only the
  `jcheng.dataset.v1` sets were re-validated (53 checks, 0 errors, all
  `pass`) after the 2026-12 naming migration.
- Merged (`1127-merged-local`), backup (`...bak-before-delete...`) and empty
  datasets are counted but are not independent training corpora.
- Dataset identity and quality are owned by this repository; device identity by
  `jcheng-devices`; runtime authority by `jcheng-system`. The Studio page is a
  projection only.
