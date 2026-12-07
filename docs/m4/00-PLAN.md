# M4 plan — JCR-MMR-002 offline annotation and QA

Status: proposed, 2026-12-03. Optional `annot` extra; no runtime default.

## Scope

The OwnerTeleop JCR-MMR-002 corpus is already imported into the native format
(`docs/OWNER-TELEOP-JCR-MMR-002.md`, `jcr-mmr-002-20261015-dualarm-41`, 41 eps / 20,652 frames). The
next stage is to label the shelf bottles with the two-stage detector and to QA
each demonstration before any policy work.

## Stages

1. **Code/config landing (this change)** — `jcheng_learning.annot` with the five
   modules, the 1015 profile and tests; no weights, no dataset, no default.
2. **Annotation smoke (external)** — run the detector on a few episodes of the
   local 1015 copy; the model weights and the reference images stay in the
   operator's `JCR-MMR-002_AGENT_ROOT`.
3. **QA evidence** — `assemble` + `qa` produce `detections.parquet` and
   `qa_report.json`; the results stay outside git.
4. **Decision** — whether the QA gates a policy dataset release; the AGPL
   boundary is recorded in `docs/m4/01-OFFLINE-ANNOT.md` and
   `LICENSE-REVIEW.md`.

## Non-goals

- No YOLO-World weights, no brand reference images and no 1015 media in git.
- No Ultralytics default dependency; the `annot` extra is opt-in.
- No changes to the training/inference extras or the `lerobot` pin.
- No robot access, no motion.

## Boundaries

The 1015 corpus is internal-only (`consent: not recorded`, `redistribution:
none`). The detector code/weights are AGPL-3.0; the extra is optional and the
operator is responsible for the licence. See `docs/m4/01-OFFLINE-ANNOT.md`.
