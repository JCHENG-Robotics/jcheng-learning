# PiPER X mainline readiness — Task D

> Read-only review of the current PiPER X mainline. No robot was started and no
> motion is authorized by this document. The software stop is not an e-stop.

## 1. Verified / partial / open

| capability | status | evidence |
|---|---|---|
| Read-only CAN, serial-pinned channels | Verified (L5, partial) | `jcheng-system/deploy/piper-cell/evidence/20261129_*` |
| Gateway request/lease/stop path | Verified on supervised moves | `20261201_tcp_probe/`, `20261201_pick_place/` |
| `JOINT_TRAJECTORY` execution | Verified on supervised moves | `20261201_pick_place/`, `20261201_tray_retry_pick_place/` |
| Close-travel gate (57.0–59.5 mm tray band) | In main, test-covered | `grasp_mve.py`; `tests/test_grasp_mve.py` |
| Pick | One good grasp with operator jaw offset; repeatability open | `20261201_tray_retry_pick_place/` |
| Place | Not seated; tray shift / ~5 mm residual | same |
| Cell → base | Partially verified (design datum; 4-point RMS 4.7 mm / LOO 8.83 mm) | `docs/CELL_FRAME.md`; memory |
| TCP 150 mm / jaw axis | Unverified; inferred from URDF and touch pose | `20261201_tcp_probe/` |
| Two-camera servo | 5 Hz fused client 100/100 COMPLETED; 10–20 Hz blocked | perception PRs #50/#54/#56/#57 |
| Wrist depth | Usable only with footprint gates; tray depth unreliable | `docs/DEPTH_TARGET.md` |
| Domain-41 DDS runtime | Authored, not a production deployment | `ACCEPTANCE.md` |

## 2. Offline fixes made

1. **Operator jaw offset** — `--target-offset-cell-y` added to `grasp_mve.py`
   (default 0.0). The 2026-12-02 session needed +0.030 m in cell y; it is now an
   explicit, test-covered parameter rather than a manual edit.
2. **Close gate confirmed** — main already refuses a lift when the 0x2A8 close
   travel is missing or outside the tray band; bad close opens and retreats.
3. **Historical regression harness** — `scripts/historical_regression.py` with
   smoke/regression/full levels and a CI fixture.
4. **Status record** — `docs/PIPER-MAINLINE-STATUS.md` records evidence links,
   blockers and the acceptance checklist so the stale 2026-11-29 page is not
   read alone.

PR: https://github.com/JCHENG-Robotics/jcheng-system/pull/141 (offset/doc);
https://github.com/JCHENG-Robotics/jcheng-system/pull/140 (regression).

## 3. Blockers

- Place is open-loop; lift slip and post-release seating are not observed.
- TCP/tool and jaw-axis metrology is not verified.
- Two-view disagreement at hover (55–63 mm) is not a runtime gate.
- Wrist depth is not reliable for the tray.
- Domain-41 DDS runtime and stop latency are unproven.
- Expired leases need an operator DELETE.
- Safety latch is `read_only`/`blocked`; reset is explicit.

## 4. Real-robot acceptance checklist (not authorization)

- [ ] New per-session motion authorization from the operator/Board.
- [ ] Cell cleared; no bystander; arm supported where needed.
- [ ] Gateway on deployed main; `truth=measured`, `fresh=true`, contract/profile
      hashes match.
- [ ] `piper_web`/capture stopped; one CAN writer only.
- [ ] Stop-path check passes (hold at measured, no sag) before transport.
- [ ] Close-travel gate observed; bad close → open/retreat, no lift.
- [ ] Place inspected after release; a non-seated place is not a success.
- [ ] Record outcome, bus state, evidence path and deviations; disarm.

## 5. Verdict

**Offline-ready for a supervised session; not production-ready.** Gateway,
execution, close gate and stop path have real evidence. Place accuracy, TCP
metrology, slip, stop latency and DDS runtime remain open. No motion is
authorized by this review.
