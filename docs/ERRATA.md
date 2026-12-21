# Errata

Dated corrections to published claims in this repository. Historical evidence,
weights, metrics and raw data are preserved; an erratum records what was
overstated and which current gate supersedes it. Old evidence files keep their
original hashes and are not silently rewritten.

## E-2026-12-19 — M2 dataset provenance overstatement (audit F2-0004)

**Affected claims (as of the 2026-12-17 sync / v0.3.0 release candidate).**

- `README.md` "M2 status (2026-11-30)" said `own-real-piper_x-20261129-000004`
  "is accepted with quality `pass` ... and `truth_source=bus_read`".
- `README.zh-CN.md`, `ACCEPTANCE.md` §7 (gates, exit condition 5 and verified
  claims), `ROADMAP.md` M2 entry status, `docs/m2/00-PLAN.md` §7–§8,
  `docs/ocu/B01-HISTORICAL-RETRIEVAL.md` data table,
  `evidence/20261129_m2-formal-entry/README.md`,
  `evidence/20261130_m2-formal-train/README.md` and `policy-card.json`,
  `evidence/20261130_m2-acceptance/README.md` and
  `acceptance-report.json`, and
  `runs/historical-experience-utilization/HXE-20261203/CROSS_DATASET_VALIDATION.md`
  described the same dataset as independently measured with
  `truth_source=bus_read`. Those evidence artifacts are kept unchanged with
  their original SHA-256 ledgers; this erratum supersedes their provenance
  claim.

**Finding.** `docs/KIC-HISTORICAL-DATA-AUDIT.md` §5 and
`docs/KIC-FULL-DATASET-AUDIT.md` §1 record that `measurements.jsonl` in
`own-real-piper_x-20261129-000004` is a copy of the state vector. The reported
zero reconstruction error is therefore self-comparison, not an independent bus
measurement. The legacy importer wrote `truth=measured`,
`truth_source=bus_read`, measurements with `source=GetBusServoState` and the
transformation `import-own-real-lerobot-v3`; that label alone does not
establish independent measurement.

**Correction.**

- `own-real-piper_x-20261129-000004` is a legacy copied-state dataset. Its
  structural quality `pass` (0 errors / 0 warnings) remains a format check
  only; it is **not** an independently measured dataset and does not qualify
  for `bus_read` training admission. Current validation reports `DQ-P07`
  inconclusive (`usable_for_training: false`) and formal M2 admission rejects
  its imported state. Its old weights, metrics, logs and raw evidence are
  preserved and remain attributed to this legacy dataset, not to independent
  measurement.
- The policy-quality verdict is unchanged: `inconclusive` (no threshold in
  `m2-action-error-v1`), with no policy-quality or hardware claim.
- New own-real PiPER imports record state-derived measurements with
  `source=lerobot.observation.state`, `independent=false`, `truth=unknown` and
  `truth_source=source_dataset`. Validation reports them inconclusive and
  formal training rejects them until independent measurement evidence exists.
- Current `truth_source=bus_read` admission requires, for every episode,
  `measurements.jsonl` records with a non-state source, `independent` not
  false, finite `positions_rad` covering the episode time span, and no
  state-derived import marker. Copied-state legacy samples and state-derived
  new samples do not qualify; a genuine independently measured control sample
  passes validation and formal admission based on that evidence.
- `configs/m2/piper-x-own-real-v1.yaml` is preserved unchanged because its
  hash is recorded in the historical train records; it pins the legacy
  dataset. It must not be reused to qualify a new dataset. Any fresh
  independently measured capture requires a new dataset ID, admission and
  config.

**Remaining unknowns.** No independently measured replacement dataset or
fresh `bus_read` import exists in this repository or its frozen evidence.
Physical calibration, execution, independent measurement and training
approval remain unverified. The 2026-11-30 weights and metrics are neither
deleted nor re-measured.
