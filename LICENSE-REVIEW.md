# License review — jcheng-learning

> Status: original code and documentation are **MIT** (owner decision,
> 2027-01-01); see [LICENSE](LICENSE). The third-party questions in section 4
> remain open.

## 1. Current facts

| Item | Fact |
|---|---|
| `LICENSE` file | MIT, `Copyright (c) 2026 Kewei (Jericho) Cheng` |
| Code in v0.2.0 | offline Python package, tests, profiles and a shell gate; no runtime node |
| Runtime dependencies | `PyYAML`, `pyarrow`, `numpy`, `Pillow`, `jsonschema`, `huggingface_hub`; optional `av` and `lerobot[dataset]` |
| Test dependencies | `pytest` (MIT), `PyYAML` (MIT) — CI only |
| Datasets | outside the repository; each carries its own license |
| Model artifacts | outside the repository (`/opt/jcheng/models/`); each carries its own license and provenance |
| Vendor code or weights | none copied |

## 2. Decision

MIT covers this repository's original code and documentation. It does not cover
datasets or model artifacts. Two points were not decided with it:

1. How dataset and model-artifact licenses are recorded and surfaced.
2. Whether a `THIRD_PARTY_NOTICES.md` is required once training dependencies
   (for example PyTorch or ROS packages) enter the repository.

## 3. Third-party inventory (to verify at M2/M3)

| Dependency | Use | Known/probable license | Risk |
|---|---|---|---|
| Python standard library | code | PSF | Low |
| PyYAML 6.0.2 | manifest/profile parsing | MIT | Low |
| pyarrow 26.0.1 | Parquet read/write | Apache-2.0 | Low; keep notices |
| numpy 2.2.6 | statistics | BSD-3-Clause | Low |
| Pillow 13.0.0 | PNG encode/decode | HPND | Low |
| jsonschema 4.26.0 | report/schema validation | MIT | Low |
| huggingface_hub 2.4.0 | public dataset download, revision pin | Apache-2.0 | Low |
| av 15.1.0 (extra) | AV1/MP4 decode | BSD-3-Clause | Low; FFmpeg build terms apply |
| lerobot[dataset] 0.7.1 (git 712d75a8, extra) | official writer / compatibility oracle | Apache-2.0 | Keep notices; pulls torch |
| torch 2.15 (extra) | LeRobot runtime | BSD-3-Clause | Large; optional only |
| ultralytics 8.3.241 (extra `annot`) | YOLO-World detector for JCR-MMR-002 offline annotation/QA | AGPL-3.0 (code and weights) | High; optional/non-default; weights outside git; legal sign-off before runtime |
| timm >=1.0 (extra `annot`) | DINOv2 brand embedding | Apache-2.0 code; weight card TBD | Low/medium; record the weight card |
| opencv-python (extra `annot`) | image decode/resize/HSV | Apache-2.0 | Low |
| pytest / pytest-cov | tests only | MIT | Low |
| ROS 2 Jazzy | M3 runtime (planned host/container) | Apache-2.0 | Not used in M1 |
| ROS 2 Humble | ArmPi compatibility only | Apache-2.0 | Not used in M1 |
| Training framework (TBD) | M2 offline | TBD | Decide before adoption |
| Datasets | M1/M2 | per dataset | Must be recorded per dataset |
| Model weights | M2/M3 | per artifact | Must not enter git |

## 4. Open questions

- [x] Confirm the copyright holder and year — `Kewei (Jericho) Cheng`, 2026.
- [x] Confirm MIT for this capability repository.
- [ ] Define the per-dataset and per-model license record.
- [ ] Decide the notice requirement for the training stack.
- [x] Record the ecosystem-wide decision in `.github/docs/license-review.md`.

## 5. Related

- [`.github/docs/license-review.md`](https://github.com/JCHENG-Robotics/.github/blob/main/docs/license-review.md)
- [Acceptance report](ACCEPTANCE.md)
- [README](README.md)
