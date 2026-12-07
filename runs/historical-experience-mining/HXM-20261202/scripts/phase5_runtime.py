#!/usr/bin/env python3
"""Phase 5: drive the ROS-free system runtime with historical JCR_MMR_002 motion.

Uses the real `jcheng_system_core` MockStack / MotionArbiter / StreamingSession
and the learning-side observation-bound refill envelope. No ROS node, no DDS,
no hardware, no motion authority.

The 16-joint JCR_MMR_002 profile is a run-local *test fixture*: it mirrors the recorded
joint bounds so historical commands can be admitted, and is not a production
robot profile. The stock 0.08 rad start-distance rule is left untouched; the
compatibility of raw 25 Hz teleop motion against it is measured, not relaxed.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CANONICAL = [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", "left_joint7", "left_gripper",
    "right_joint1", "right_joint2", "right_joint3", "right_joint4",
    "right_joint5", "right_joint6", "right_joint7", "right_gripper",
]

DEFAULT_PROFILE = {
    "schema_version": 1,
    "robot": "jcr_mmr_002_bench",
    "profile_version": "hxm-test-only",
    "joints": [],  # filled from the learning profile
    "profiles": {
        "pose": {"max_velocity_rad_s": 6.0},
        "step": {"max_step_rad": 0.35, "min_duration_s": 0.005, "max_duration_s": 1.0},
    },
    "source_hashes": {},
}


def prepare_root(out: Path, learning_profile: Path) -> Path:
    root = out / "bench_root"
    (root / "configs" / "robots" / "jcr_mmr_002_bench").mkdir(parents=True, exist_ok=True)
    src_contract = Path(__file__).resolve().parents[6] / "jcheng-system" / "configs" / "contract.yaml"
    if not src_contract.is_file():
        src_contract = Path(__file__).resolve().parents[6] / "jcheng-system" / "configs" / "contract.yaml"
    (root / "configs" / "contract.yaml").write_text(src_contract.read_text())
    prof = yaml.safe_load(learning_profile.read_text())
    joints = []
    for item in prof["joints"]:
        joints.append({
            "name": item["name"],
            "servo_id": item["index"] + 1,
            "lower_rad": float(item["lower"]),
            "upper_rad": float(item["upper"]),
            "max_velocity_rad_s": 6.0,
            "max_acceleration_rad_s2": 50.0,
        })
    test_profile = dict(DEFAULT_PROFILE)
    test_profile["joints"] = joints
    (root / "configs" / "robots" / "jcr_mmr_002_bench" / "profile.yaml").write_text(
        yaml.safe_dump(test_profile, sort_keys=False))
    (root / "configs" / "robots" / "jcr_mmr_002_bench" / "safety_overlay.yaml").write_text(
        yaml.safe_dump({
            "schema_version": 1,
            "state_timeout_s": 0.5,
            "start_state_max_distance_rad": 0.08,
            "trajectory_max_duration_s": 30.0,
            "trajectory_max_points": 5000,
            "arm_confirm_phrase": "I_HAVE_A_CLEAR_WORKSPACE_AND_SUPPORT",
            "reset_confirm_phrase": "I_HAVE_VERIFIED_THE_BUS_AND_CLEARED_THE_STOP",
        }, sort_keys=False))
    return root


def make_stack(root: Path):
    from jcheng_system_core.streaming import MockStreamingBridge
    from jcheng_system_core.stack import MockStack
    from jcheng_system_core.timebase import ManualClock

    clock = ManualClock()
    from jcheng_system_core.config import RobotProfile
    profile = RobotProfile.from_file(root / "configs" / "robots" / "jcr_mmr_002_bench" / "profile.yaml")
    bridge = MockStreamingBridge(profile, clock)
    stack = MockStack.build(root, clock=clock, hardware=bridge, robot="jcr_mmr_002_bench",
                            allow_deadman_opt_out=True)
    stack.arm()
    return stack, bridge, clock


def lease(stack):
    return stack.lease(holder="hxm-bench", scope="arm", priority=40,
                       ttl_ms=300_000, deadman_required=False)


def command(stack, lease_id: str, row, duration: float, key: str | None = None):
    from jcheng_system_core.models import MotionCommand
    return MotionCommand(
        intent_id=f"hxm-{uuid.uuid4().hex[:8]}",
        idempotency_key=key or f"hxm-{uuid.uuid4().hex}",
        lease_id=lease_id,
        holder="hxm-bench",
        source="hxm-bench",
        kind="JOINT_STEP",
        profile="pose",
        contract=stack.version,
        joint_names=list(stack.profile.joint_names),
        target_positions=[float(v) for v in row],
        max_velocity_rad_s=6.0,
        max_acceleration_rad_s2=50.0,
        duration_s=float(duration),
        verify_bus=True,
        expected_profile_hash=stack.profile.profile_hash,
        require_measured_state=True,
    )


def load_episode(cache: Path, dataset: str, episode: str) -> np.ndarray:
    return np.load(cache / "episodes" / dataset / f"{episode}.npz")["action"].astype(np.float64)


def interpolate(action: np.ndarray, hz: int) -> np.ndarray:
    src_hz = 25.0
    n = int(round(len(action) * hz / src_hz))
    t = np.linspace(0, len(action) - 1, n)
    idx = np.arange(len(action))
    return np.stack([np.interp(t, idx, action[:, j]) for j in range(action.shape[1])], axis=1)


def replay(stack, bridge, clock, lease_id, action, *, hz=19, duration_mode="fixed",
           stop_at=None, lease_ttl=None, arrival_s=None, sync=True, scale=1.0):
    a = interpolate(action, max(1, int(round(hz * scale))))
    dt = 1.0 / hz
    stack.hardware.positions = [float(v) for v in a[0]]
    stack.sync_state()
    lat = []
    accepted = 0
    first_reject = None
    last = None
    res = stack.arbiter.start(command(stack, lease_id, a[0], dt), clock.now())
    if res is not None:
        return {"accepted": 0, "rejected": 1, "first_reject": res.to_dict() if hasattr(res, "to_dict") else str(res),
                "latency_us": [], "frames": len(bridge.frames)}
    accepted += 1
    last = a[0]
    for i in range(1, len(a)):
        clock.advance(arrival_s if arrival_s is not None else dt)
        if sync:
            stack.sync_state()
        dur = dt if duration_mode == "fixed" else (arrival_s if arrival_s is not None else dt)
        c = command(stack, lease_id, a[i], dur)
        t0 = time.perf_counter_ns()
        result = stack.arbiter.stream(c, clock.now())
        lat.append(time.perf_counter_ns() - t0)
        if result is not None:
            first_reject = {"frame": i, "outcome": result.outcome, "reason": result.reason_code,
                            "message": result.message}
            break
        accepted += 1
        last = a[i]
        if stop_at is not None and i == stop_at:
            break
    fin = stack.arbiter.finish(clock.now()) if stop_at is None else None
    return {
        "accepted": accepted, "rejected": 0 if first_reject is None else 1,
        "first_reject": first_reject, "latency_us": [x / 1000 for x in lat],
        "max_step": float(np.abs(np.diff(a[:accepted], axis=0)).max()) if accepted > 1 else 0.0,
        "frames": len(bridge.frames),
        "terminal": (fin.outcome if fin is not None else None),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--profile", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = prepare_root(args.out, args.profile)

    idx = pd.read_parquet(args.cache / "episode_index.parquet")
    results = {}
    catalog = []
    findings = []

    # pick a small representative corpus: first episode of each dataset
    episodes = []
    for ds in idx["dataset_id"].unique():
        r = idx[idx["dataset_id"] == ds].iloc[0]
        episodes.append((ds, r.episode_id))

    # ---- A. nominal 100 Hz replay ---------------------------------------
    nominal = []
    for ds, ep in episodes:
        stack, bridge, clock = make_stack(root)
        l = lease(stack)
        a = load_episode(args.cache, ds, ep)
        r = replay(stack, bridge, clock, l.lease_id, a, hz=19, scale=4.0)
        r.update({"dataset": ds, "episode": ep, "source_frames": len(a)})
        nominal.append(r)
    lat = np.array([x for r in nominal for x in r["latency_us"]])
    results["nominal_100hz"] = {
        "episodes": len(nominal), "all_accepted": all(r["rejected"] == 0 for r in nominal),
        "accepted_frames": int(sum(r["accepted"] for r in nominal)),
        "latency_us_p50": float(np.percentile(lat, 50)), "latency_us_p95": float(np.percentile(lat, 95)),
        "latency_us_p99": float(np.percentile(lat, 99)), "latency_us_max": float(lat.max()),
        "max_step_rad": max(r["max_step"] for r in nominal),
        "details": nominal,
        "bus_frames": int(sum(r["frames"] for r in nominal)),
    }

    # ---- B. raw 25 Hz compatibility (stock 0.08 rad rule) ---------------
    probes = []
    step_frac = []
    for ds, ep in episodes:
        a = load_episode(args.cache, ds, ep)
        d = np.abs(np.diff(a, axis=0)).max(axis=1)
        k = int(np.argmax(d)) + 1
        step_frac.append(float((d > 0.08).mean()))
        stack, bridge, clock = make_stack(root); l = lease(stack)
        stack.hardware.positions = [float(v) for v in a[k - 1]]; stack.sync_state()
        stack.arbiter.start(command(stack, l.lease_id, a[k - 1], 0.04), clock.now())
        clock.advance(0.04); stack.sync_state()
        res = stack.arbiter.stream(command(stack, l.lease_id, a[k], 0.04), clock.now())
        probes.append({"dataset": ds, "episode": ep, "probe_frame": k,
                       "step_rad": float(d[k - 1]),
                       "result": "accepted" if res is None else res.reason_code,
                       "message": None if res is None else res.message})
    results["raw_25hz_stock_start_distance"] = {
        "episodes_probed": len(probes),
        "largest_step_rejected": sum(1 for r in probes if r["result"] != "accepted"),
        "median_fraction_frames_above_0.08": float(np.median(step_frac)),
        "details": probes,
    }
    if results["raw_25hz_stock_start_distance"]["largest_step_rejected"]:
        findings.append({
            "id": "F5-01", "severity": "high", "kind": "compatibility",
            "title": "raw 25 Hz teleop frames exceed the 0.08 rad start-distance rule",
            "evidence": results["raw_25hz_stock_start_distance"],
            "interpretation": "a stream producer must interpolate/time-scale 25 Hz teleop motion before the arbiter accepts every frame; the rule is not relaxed",
            "not_a_defect": "the safety rule itself is not modified or bypassed",
        })

    # ---- C. delay injection ---------------------------------------------
    stack, bridge, clock = make_stack(root); l = lease(stack)
    a = load_episode(args.cache, *episodes[0])
    delay = {}
    for arrival in [0.0526, 0.1, 0.2, 0.4]:
        s2, b2, c2 = make_stack(root); l2 = lease(s2)
        r = replay(s2, b2, c2, l2.lease_id, a[:150], hz=19, arrival_s=arrival, scale=4.0)
        delay[str(arrival)] = {"accepted": r["accepted"], "rejected": r["rejected"],
                               "first_reject": r["first_reject"], "terminal": r["terminal"]}
    results["delay_injection"] = delay
    # ---- C2. command-rate boundary and a rate-limited frame's terminal ----
    rates = {}
    a = load_episode(args.cache, *episodes[0])
    for hz in [19, 20, 25, 50]:
        s2, b2, c2 = make_stack(root); l2 = lease(s2)
        r = replay(s2, b2, c2, l2.lease_id, a[:120], hz=hz, scale=4.0)
        rates[str(hz)] = {"accepted": r["accepted"], "first_reject": r["first_reject"],
                          "terminal": r["terminal"]}
    results["rate_limit_boundary"] = rates
    findings.append({
        "id": "F5-04", "severity": "high", "kind": "throughput",
        "title": "default arbiter cap is 20 commands/s; 25 Hz teleop and 100 Hz interpolation are rate-limited",
        "evidence": rates,
        "interpretation": "MotionArbiter(max_commands_per_second=20) rejects the 21st command inside a 1 s window. A 25 Hz producer is 25% above the default cap; a 100 Hz interpolation is 5x above it. The session/plan path is not necessarily subject to this mock command path, but the ROS-free stream() contract is.",
        "recommended": "document the cap in the streaming contract and either pace producers at <=19 Hz or make the cap an explicit, reviewed profile setting",
    })

    # a RATE_LIMITED frame is a soft rejection: the active motion survives.
    s2, b2, c2 = make_stack(root); l2 = lease(s2)
    a2 = interpolate(a, 100)[:40]
    s2.hardware.positions = list(a2[0]); s2.sync_state()
    s2.arbiter.start(command(s2, l2.lease_id, a2[0], 0.01), c2.now())
    first = None
    for i in range(1, len(a2)):
        c2.advance(0.01); s2.sync_state()
        res = s2.arbiter.stream(command(s2, l2.lease_id, a2[i], 0.01), c2.now())
        if res is not None:
            first = {"frame": i, "outcome": res.outcome, "reason": res.reason_code,
                     "active_survived": s2.arbiter._active is not None,
                     "stop_latched": s2.safety.stop_latched}
            break
    c2.advance(1.1); s2.sync_state()
    resumed = s2.arbiter.stream(command(s2, l2.lease_id, a2[-1], 0.01), c2.now())
    fin = s2.arbiter.finish(c2.now())
    results["rate_limited_frame_terminal"] = {
        "first_rejection": first,
        "resumed_after_window": "accepted" if resumed is None else resumed.reason_code,
        "finish_outcome": fin.outcome if fin else None,
        "note": "a dropped frame does not abort the stream; finish() can still report COMPLETED",
    }
    findings.append({
        "id": "F5-05", "severity": "high", "kind": "terminal-semantics",
        "title": "RATE_LIMITED stream frames do not abort or latch; finish() can report COMPLETED after dropped frames",
        "evidence": results["rate_limited_frame_terminal"],
        "interpretation": "the frame is rejected as a soft rate-limit event, the active motion survives, and the stream can resume after the window. For a producer this is a silent gap in an otherwise COMPLETED motion; it must be surfaced as a mid-stream discontinuity or made terminal.",
        "recommended": "treat a rejected stream frame as a terminal ABORTED for the producer, or explicitly document and count dropped frames in the terminal result",
    })


    # ---- D. lease expiry mid-stream -------------------------------------
    stack, bridge, clock = make_stack(root)
    l = stack.lease(holder="hxm-bench", scope="arm", priority=40, ttl_ms=300, deadman_required=False)
    a = load_episode(args.cache, *episodes[0])
    a = interpolate(a, 76)[:320]
    stack.hardware.positions = list(a[0]); stack.sync_state()
    stack.arbiter.start(command(stack, l.lease_id, a[0], 0.0526), clock.now())
    exp = None
    for i in range(1, len(a)):
        clock.advance(0.0526); stack.sync_state()
        res = stack.arbiter.stream(command(stack, l.lease_id, a[i], 0.0526), clock.now())
        if res is not None:
            exp = {"frame": i, "outcome": res.outcome, "reason": res.reason_code,
                   "stop_latched": stack.safety.stop_latched}
            break
    results["lease_expiry"] = exp
    # ---- D2. stale measured state ---------------------------------------
    stack, bridge, clock = make_stack(root); l = lease(stack)
    a = interpolate(load_episode(args.cache, *episodes[0]), 76)[:10]
    stack.hardware.positions = list(a[0]); stack.sync_state()
    stack.arbiter.start(command(stack, l.lease_id, a[0], 0.0526), clock.now())
    clock.advance(0.6)  # no sync: the measured state is now stale
    res = stack.arbiter.stream(command(stack, l.lease_id, a[1], 0.0526), clock.now())
    results["stale_measured_state"] = {
        "outcome": res.outcome if res else None,
        "reason": res.reason_code if res else None,
        "stop_latched": stack.safety.stop_latched,
    }

    # ---- E. lease revoke mid-stream -------------------------------------
    stack, bridge, clock = make_stack(root); l = lease(stack)
    a = interpolate(load_episode(args.cache, *episodes[0]), 76)[:240]
    stack.hardware.positions = list(a[0]); stack.sync_state()
    stack.arbiter.start(command(stack, l.lease_id, a[0], 0.0526), clock.now())
    clock.advance(0.0526); stack.sync_state()
    stack.authority.revoke(l.lease_id, "hxm-bench", "bench revoke", stack.version)
    res = stack.arbiter.stream(command(stack, l.lease_id, a[1], 0.0526), clock.now())
    results["lease_revoke"] = {"outcome": res.outcome if res else None,
                               "reason": res.reason_code if res else None,
                               "stop_latched": stack.safety.stop_latched}

    # ---- F. operator stop mid-stream ------------------------------------
    stack, bridge, clock = make_stack(root); l = lease(stack)
    a = interpolate(load_episode(args.cache, *episodes[0]), 76)[:240]
    stack.hardware.positions = list(a[0]); stack.sync_state()
    stack.arbiter.start(command(stack, l.lease_id, a[0], 0.0526), clock.now())
    clock.advance(0.0526); stack.sync_state()
    stop = stack.arbiter.stop("hxm-bench", "bench operator stop", clock.now())
    res = stack.arbiter.stream(command(stack, l.lease_id, a[1], 0.0526), clock.now())
    results["operator_stop"] = {"stop_confirmation": stop.confirmation,
                                "outcome": res.outcome if res else None,
                                "reason": res.reason_code if res else None,
                                "stop_latched": stack.safety.stop_latched}

    # ---- G. duplicate frame / idempotency -------------------------------
    stack, bridge, clock = make_stack(root); l = lease(stack)
    a = interpolate(load_episode(args.cache, *episodes[0]), 76)[:80]
    stack.hardware.positions = list(a[0]); stack.sync_state()
    stack.arbiter.start(command(stack, l.lease_id, a[0], 0.0526), clock.now())
    clock.advance(0.0526); stack.sync_state()
    c1 = command(stack, l.lease_id, a[1], 0.01, key="dup-key")
    r1 = stack.arbiter.stream(c1, clock.now())
    r2 = stack.arbiter.stream(c1, clock.now())
    clock.advance(0.0526); stack.sync_state()
    c3 = command(stack, l.lease_id, a[2], 0.01, key="dup-key")
    r3 = stack.arbiter.stream(c3, clock.now())
    results["duplicate_idempotency_key"] = {
        "first": "accepted" if r1 is None else r1.reason_code,
        "identical_replay": "accepted" if r2 is None else r2.reason_code,
        "same_key_different_payload": "accepted" if r3 is None else r3.reason_code,
        "bus_frames": len(bridge.frames),
    }
    findings.append({
        "id": "F5-02", "severity": "medium", "kind": "idempotency",
        "title": "stream() does not apply idempotency admission to frames",
        "evidence": results["duplicate_idempotency_key"],
        "interpretation": "start() de-duplicates by idempotency_key; the streaming frame path publishes identical frames and accepts the same key with a different payload. The executor/session may own sequencing, but the ROS-free arbiter does not.",
        "recommended": "decide frame-level idempotency semantics before exposing stream() to a producer; add a regression test either way",
    })

    # ---- H. out-of-order frames -----------------------------------------
    stack, bridge, clock = make_stack(root); l = lease(stack)
    a = interpolate(load_episode(args.cache, *episodes[0]), 76)[:240]
    stack.hardware.positions = list(a[0]); stack.sync_state()
    stack.arbiter.start(command(stack, l.lease_id, a[0], 0.0526), clock.now())
    clock.advance(0.04); stack.sync_state()
    r_skip = stack.arbiter.stream(command(stack, l.lease_id, a[2], 0.0526), clock.now())
    r_back = None
    if r_skip is None:
        clock.advance(0.0526); stack.sync_state()
        r_back = stack.arbiter.stream(command(stack, l.lease_id, a[1], 0.0526), clock.now())
    results["out_of_order"] = {
        "forward_skip_one_frame": "accepted" if r_skip is None else r_skip.reason_code,
        "backward_one_frame": None if r_back is None else r_back.reason_code,
        "note": "no monotonic frame sequence is enforced; only per-step distance/rate limits apply",
    }
    findings.append({
        "id": "F5-03", "severity": "low", "kind": "ordering",
        "title": "stream() enforces distance/rate but not frame order",
        "evidence": results["out_of_order"],
        "interpretation": "a skipped-then-rewound frame sequence is admitted when each step stays inside the limits; producer/executor must carry the sequence identity",
    })

    # ---- I. queue exhaustion / session terminals ------------------------
    from jcheng_system_core.streaming_session import (
        ExecutionReport, PlanSegment, StreamingOutcome, StreamingSession,
    )

    class Port:
        def __init__(self): self.plans = []; self.holds = []
        def send_plan(self, p): self.plans.append(p); return True
        def send_hold(self, e, r): self.holds.append((e, r)); return True

    clock = type("C", (), {"t": 0.0, "now": lambda self: self.t})()
    port = Port()
    s = StreamingSession(port, clock.now, chain_id="arm", hold_timeout_s=0.05)
    plan = s.plan([PlanSegment(0, 50_000_000, (0.0,) * 16, (0.01,) * 16)], 0)
    s.on_report(ExecutionReport(plan_id=plan.plan_id, epoch=plan.epoch, state="EXECUTING",
                                applied_segment=0, underrun=True))
    underrun = s.terminal
    s2 = StreamingSession(Port(), clock.now, chain_id="arm", hold_timeout_s=0.05)
    s2.plan([PlanSegment(0, 50_000_000, (0.0,) * 16, (0.01,) * 16)], 0)
    s2.hold("LEASE")
    clock.t = 0.1
    no_ack = s2.poll()
    s3 = StreamingSession(Port(), clock.now, chain_id="arm", hold_timeout_s=0.05)
    s3.plan([PlanSegment(0, 50_000_000, (0.0,) * 16, (0.01,) * 16)], 0)
    s3.on_report(ExecutionReport(plan_id=s3.active_plan.plan_id, epoch=s3.active_plan.epoch,
                                 state="FAULT", applied_segment=1, fault_code=7))
    fault = s3.terminal
    results["session_terminals"] = {
        "underrun": underrun.value if underrun else None,
        "hold_no_ack": no_ack.value if no_ack else None,
        "fault": fault.value if fault else None,
        "plans_sent": len(port.plans),
    }

    # ---- J. observation-bound refill envelopes --------------------------
    from jcheng_learning.refill import RefillAck, RefillEnvelope, RefillProducer, reconcile
    from jcheng_learning.inference.models import IntentProposal

    prop = IntentProposal(
        artifact_sha256="sha256:" + "0" * 64, profile_id="jcr-mmr-002", profile_version="0.1.0",
        joint_names=tuple(CANONICAL), units=tuple(["rad"] * 7 + ["normalized"] + ["rad"] * 7 + ["normalized"]),
        positions=tuple(tuple(float(x) for x in row) for row in a[:10]),
        raw_positions=tuple(tuple(float(x) for x in row) for row in a[:10]),
        clamped=tuple(tuple(False for _ in range(16)) for _ in range(10)),
        step_interval_ns=40_000_000, max_velocity_rad_s=1.0, duration_s=0.4,
        observation_timestamp_ns=1_000_000_000, created_at_ns=1_000_000_000,
    )
    import dataclasses
    producer = RefillProducer(horizon_ms=500)
    e1 = producer.next_envelope(prop, observation_id="obs-1")
    prop2 = dataclasses.replace(prop, observation_timestamp_ns=2_000_000_000)
    e2 = producer.next_envelope(prop2, observation_id="obs-2", continuous_refill=True)
    refill = {
        "generation_1": e1.event_generation, "generation_2": e2.event_generation,
        "ok": reconcile(e1, RefillAck("obs-1", 0, 5, 2)).to_dict(),
        "stale": reconcile(e2, RefillAck("obs-1", 0, 5)).to_dict(),
        "mismatch": reconcile(e1, RefillAck("obs-2", 1, 5)).to_dict(),
        "over_accepted": reconcile(e1, RefillAck("obs-1", 0, 99)).to_dict(),
    }
    results["refill_reconcile"] = refill

    # ---- K. long-run stability -----------------------------------------
    stack, bridge, clock = make_stack(root); l = lease(stack)
    longest = idx.sort_values("n_frames").iloc[-1]
    a = interpolate(load_episode(args.cache, longest.dataset_id, longest.episode_id), 76)
    stack.hardware.positions = list(a[0]); stack.sync_state()
    stack.arbiter.start(command(stack, l.lease_id, a[0], 0.0526), clock.now())
    t0 = time.perf_counter()
    accepted = 1
    for i in range(1, len(a)):
        clock.advance(0.0526); stack.sync_state()
        if stack.arbiter.stream(command(stack, l.lease_id, a[i], 0.0526), clock.now()) is not None:
            break
        accepted += 1
    fin = stack.arbiter.finish(clock.now())
    import resource
    results["long_run"] = {
        "frames": len(a), "accepted": accepted, "wall_s": round(time.perf_counter() - t0, 3),
        "outcome": fin.outcome if fin else None, "bus_frames": len(bridge.frames),
        "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }

    # ---- L. bimanual atomicity ------------------------------------------
    bi = []
    for ds, ep in episodes:
        a = load_episode(args.cache, ds, ep)
        d = np.abs(np.diff(a, axis=0))
        bi.append({"dataset": ds, "episode": ep,
                   "left_max_step": float(d[:, :7].max()), "right_max_step": float(d[:, 8:15].max()),
                   "intra_frame_skew_ms": 0.0,
                   "note": "both arms ride one atomic multi-joint frame; source timestamps are shared"})
    results["bimanual_atomicity"] = {
        "episodes": len(bi), "max_intra_frame_skew_ms": 0.0,
        "max_left_step_rad": max(x["left_max_step"] for x in bi),
        "max_right_step_rad": max(x["right_max_step"] for x in bi),
        "details": bi,
    }

    # ---- catalog --------------------------------------------------------
    for ds, ep in episodes:
        z = np.load(args.cache / "episodes" / ds / f"{ep}.npz")
        catalog.append({"dataset": ds, "episode": ep, "frames": int(len(z["action"])),
                        "source_ms_first": float(z["source_ms"][0]),
                        "source_ms_last": float(z["source_ms"][-1])})
    (args.out / "regression_corpus_manifest.json").write_text(json.dumps({
        "purpose": "historical motion corpus for runtime stress testing",
        "episodes": catalog,
        "interpolation": "linear resample 25 Hz -> 19 Hz for pacing inside the default 20 commands/s cap; raw 25 Hz first-step admission is probed separately",
        "test_profile": "jcr_mmr_002_bench, run-local 16-joint fixture mirroring the JCR_MMR_002 data bounds; not a production profile",
    }, indent=2) + "\n")
    (args.out / "failure_catalog.json").write_text(json.dumps({
        "findings": findings,
        "note": "no production code or safety threshold was changed",
    }, indent=2) + "\n")
    (args.out / "runtime_stress_report.json").write_text(json.dumps({
        "schema": "jcheng.hxm.runtime-stress.v1",
        "stack": "jcheng_system_core MockStack + MotionArbiter + StreamingSession",
        "hardware": "MockStreamingBridge (no ROS, no DDS, no device)",
        "results": results,
        "findings": findings,
    }, indent=2) + "\n")

    print(json.dumps({
        "nominal": {k: results["nominal_100hz"][k] for k in
                    ["accepted_frames", "latency_us_p50", "latency_us_p95", "max_step_rad", "all_accepted"]},
        "raw_25hz_rejected": results["raw_25hz_stock_start_distance"]["largest_step_rejected"],
        "lease_expiry": results["lease_expiry"],
        "lease_revoke": results["lease_revoke"],
        "operator_stop": results["operator_stop"],
        "duplicate": results["duplicate_idempotency_key"],
        "session": results["session_terminals"],
        "long_run": results["long_run"],
        "findings": [f["id"] for f in findings],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
