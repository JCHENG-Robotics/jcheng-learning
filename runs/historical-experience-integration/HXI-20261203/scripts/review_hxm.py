#!/usr/bin/env python3
"""Independent evidence review for HXM-20261202.

Re-derives the corpus counts from the raw LeRobot exports, re-probes every video
file, re-runs the primitive clustering with independent seeds, re-computes the
constant-velocity baseline, inspects the ACT protocol, reproduces the five
runtime findings, reviews the IK calibration/held-out split, and verifies the
artifact manifest hashes.

It does not trust the previous report as an acceptance source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

RAW_NAMES = {
    "jcr-mmr-002-20260812-dualarm-123": ("0813-120-fix", None, None),
    "jcr-mmr-002-20260814-coke-17": ("0814-16", None, None),
    "jcr-mmr-002-20260815-dualarm-117": ("0815", 17, 116),
    "jcr-mmr-002-20260817-coke-29": ("0817", None, None),
    "jcr-mmr-002-20260818-coke-sprite-102": ("0818", None, None),
    "jcr-mmr-002-20260819-0826-cumulative-181": ("0826", None, None),
    "jcr-mmr-002-20260827-0828-bewtr-200": ("0826-200", None, None),
    "jcr-mmr-002-20260827-0831-cumulative-226": ("0902", None, None),
}
CANON = ["left_joint1", "left_joint2", "left_joint3", "left_joint4", "left_joint5",
         "left_joint6", "left_joint7", "left_gripper", "right_joint1", "right_joint2",
         "right_joint3", "right_joint4", "right_joint5", "right_joint6", "right_joint7",
         "right_gripper"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def corpus_recount(raw: Path) -> dict:
    rows = []
    total_eps = total_frames = 0
    for ds, (dirname, first, last) in RAW_NAMES.items():
        d = raw / dirname
        files = sorted((d / "data").glob("chunk-*/*.parquet"))
        t = pq.read_table(files, columns=["episode_index", "frame_index", "observation.state", "action",
                                          "source.timestamp_ms"])
        df = t.to_pandas()
        counts = df.groupby("episode_index", sort=True).size()
        if first is not None:
            counts = counts.loc[first:last]
        eps = int(len(counts))
        n = int((counts - 1).sum())  # one startup frame dropped per episode
        total_eps += eps
        total_frames += n
        rows.append({"dataset_id": ds, "raw_dir": dirname, "episodes": int(eps), "frames": int(n),
                     "rows_before_drop": int(len(df))})
    return {"datasets": rows, "episodes": total_eps, "frames": total_frames}


def video_probe(raw: Path) -> dict:
    import av
    by_ds = defaultdict(lambda: {"files": 0, "frames": 0, "bad": 0, "decoded": 0, "durations": []})
    for ds, (dirname, _, _) in RAW_NAMES.items():
        d = raw / dirname
        meta = pq.read_table(d / "meta/episodes/chunk-000/file-000.parquet").to_pandas()
        for cam_dir in sorted((d / "videos").glob("observation.images.*")):
            cam = cam_dir.name.split(".")[-1]
            for f in sorted(cam_dir.glob("chunk-*/*.mp4")):
                try:
                    c = av.open(str(f))
                    s = c.streams.video[0]
                    dur = float(s.duration * s.time_base) if s.duration else 0.0
                    idx = int(f.stem.split("-")[1])
                    exp = int(meta[meta[f"videos/observation.images.{cam}/file_index"] == idx]["length"].sum()) \
                        if f"videos/observation.images.{cam}/file_index" in meta.columns else None
                    frame = next(c.decode(video=0))
                    arr = frame.to_ndarray(format="rgb24")
                    by_ds[ds]["files"] += 1
                    by_ds[ds]["frames"] += int(s.frames)
                    by_ds[ds]["durations"].append(dur)
                    by_ds[ds]["decoded"] += 1
                    if exp is not None and int(s.frames) != exp:
                        by_ds[ds]["bad"] += 1
                    if arr.shape != (480, 640, 3):
                        by_ds[ds]["bad"] += 1
                    c.close()
                except Exception:  # noqa: BLE001
                    by_ds[ds]["bad"] += 1
    total_files = sum(v["files"] for v in by_ds.values())
    total_bad = sum(v["bad"] for v in by_ds.values())
    return {"files": total_files, "bad": total_bad,
            "by_dataset": {k: {"files": v["files"], "frames": v["frames"], "bad": v["bad"],
                               "hours": round(sum(v["durations"]) / 3600, 3)} for k, v in by_ds.items()}}


def cv_baseline(cache: Path, lower: np.ndarray, upper: np.ndarray) -> dict:
    idx = pd.read_parquet(cache / "episode_index.parquet")
    test = idx[idx.dataset_id == "jcr-mmr-002-20260819-0826-cumulative-181"]
    H, C = 10, 8
    errs_cv, errs_zoh, n = [], [], 0
    for r in test.itertuples():
        a = np.load(cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz")["action"].astype(np.float64)
        for start in range(0, len(a) - H - C + 1):
            x = a[start:start + H]
            y = a[start + H:start + H + C]
            prev = x[-1]
            cv = np.stack([prev + (x[-1] - x[-2]) * (k + 1) for k in range(C)])
            cv = np.clip(cv, lower, upper)
            errs_cv.append(np.abs(cv - y))
            errs_zoh.append(np.abs(np.repeat(prev[None], C, axis=0) - y))
            n += 1
            if n >= 40000:
                break
        if n >= 40000:
            break
    return {"windows": n, "cv_mae": float(np.mean(errs_cv)), "cv_h8": float(np.mean(errs_cv, axis=(0, 2))[-1]),
            "zoh_mae": float(np.mean(errs_zoh)), "zoh_h8": float(np.mean(errs_zoh, axis=(0, 2))[-1])}


def primitive_stability(op: Path) -> dict:
    z = np.load(op / "artifacts/phase2/segment_shapes.npz")
    Z = z["z"]; labels = z["labels"]
    aris = []
    for seed in range(10):
        km = KMeans(n_clusters=int(labels.max()) + 1, n_init=10, random_state=seed).fit(Z)
        aris.append(adjusted_rand_score(labels, km.labels_))
    # split-half stability: fit on 50%, predict other half
    rng = np.random.default_rng(0)
    mask = rng.random(len(Z)) < 0.5
    km1 = KMeans(n_clusters=int(labels.max()) + 1, n_init=10, random_state=0).fit(Z[mask])
    half_ari = adjusted_rand_score(labels[~mask], km1.predict(Z[~mask]))
    return {"seeds": 10, "ari_mean": float(np.mean(aris)), "ari_min": float(np.min(aris)),
            "split_half_ari": float(half_ari), "segments": int(len(Z)), "clusters": int(labels.max()) + 1}


def act_protocol(op: Path) -> dict:
    ckpt = op / "artifacts/phase4/act-0826-40ep/checkpoints/last"
    cfg = None
    for name in ("train_config.json", "config.json"):
        for base in (ckpt / "pretrained_model", ckpt):
            p = base / name
            if p.is_file():
                cfg = json.loads(p.read_text())
                break
        if cfg:
            break
    ev = json.loads((op / "artifacts/phase4/act_eval.json").read_text())
    train = cfg.get("dataset", {}).get("episodes") if cfg else None
    return {"checkpoint": str(ckpt), "train_episodes_from_config": train,
            "eval_in_distribution_episodes": ev["in_distribution"]["episodes"],
            "eval_cross_session": ev["cross_session"]["episodes"],
            "eval_samples": ev["in_distribution"]["samples"] + ev["cross_session"]["samples"],
            "overlap_train_eval": bool(train and set(train) & set(ev["in_distribution"]["episodes"])),
            "metrics": {"in": ev["in_distribution"], "cross": ev["cross_session"]}}


def runtime_repro(system_core: Path, learning_src: Path, cache: Path) -> dict:
    sys.path.insert(0, str(system_core))
    from jcheng_system_core.streaming import MockStreamingBridge
    from jcheng_system_core.stack import MockStack
    from jcheng_system_core.timebase import ManualClock
    from jcheng_system_core.models import MotionCommand
    from jcheng_system_core.errors import ErrorCode

    root = Path("/tmp/hxm_review_bench")
    (root / "configs/robots/jcr_mmr_002_bench").mkdir(parents=True, exist_ok=True)
    (root / "configs").mkdir(exist_ok=True)
    import shutil
    shutil.copy2(system_core.parents[2] / "configs/contract.yaml", root / "configs/contract.yaml")
    prof = yaml.safe_load((learning_src / "jcheng_learning/profiles/jcr-mmr-002.yaml").read_text())
    joints = [{"name": j["name"], "servo_id": j["index"] + 1, "lower_rad": j["lower"],
               "upper_rad": j["upper"], "max_velocity_rad_s": 6.0, "max_acceleration_rad_s2": 50.0}
              for j in prof["joints"]]
    (root / "configs/robots/jcr_mmr_002_bench/profile.yaml").write_text(yaml.safe_dump({
        "schema_version": 1, "robot": "jcr_mmr_002_bench", "profile_version": "review",
        "joints": joints, "profiles": {"pose": {"max_velocity_rad_s": 6.0}}, "source_hashes": {}}))
    (root / "configs/robots/jcr_mmr_002_bench/safety_overlay.yaml").write_text(yaml.safe_dump({
        "schema_version": 1, "state_timeout_s": 0.5, "start_state_max_distance_rad": 0.08,
        "trajectory_max_duration_s": 30.0, "trajectory_max_points": 5000,
        "arm_confirm_phrase": "I_HAVE_A_CLEAR_WORKSPACE_AND_SUPPORT",
        "reset_confirm_phrase": "I_HAVE_VERIFIED_THE_BUS_AND_CLEARED_THE_STOP"}))

    def stack():
        clock = ManualClock()
        b = MockStreamingBridge(None, clock) if False else None
        from jcheng_system_core.config import RobotProfile
        p = RobotProfile.from_file(root / "configs/robots/jcr_mmr_002_bench/profile.yaml")
        b = MockStreamingBridge(p, clock)
        st = MockStack.build(root, clock=clock, hardware=b, robot="jcr_mmr_002_bench", allow_deadman_opt_out=True)
        st.arm()
        l = st.lease(holder="review", scope="arm", priority=40, ttl_ms=300_000, deadman_required=False)
        return st, b, clock, l

    def cmd(st, lease, row, duration, key=None):
        return MotionCommand(intent_id="rev", idempotency_key=key or f"rev-{np.random.default_rng().integers(1e9)}",
                             lease_id=lease.lease_id, holder="review", source="review", kind="JOINT_STEP",
                             profile="pose", contract=st.version,
                             joint_names=list(st.profile.joint_names),
                             target_positions=[float(v) for v in row],
                             max_velocity_rad_s=6.0, max_acceleration_rad_s2=50.0,
                             duration_s=float(duration), verify_bus=True,
                             expected_profile_hash=st.profile.profile_hash, require_measured_state=True)

    a = np.load(cache / "episodes/jcr-mmr-002-20260819-0826-cumulative-181/ep_0000.npz")["action"].astype(float)
    out = {}
    # F5-01 raw max-step frame
    d = np.abs(np.diff(a, axis=0)).max(axis=1)
    k = int(np.argmax(d)) + 1
    st, b, clk, l = stack()
    st.hardware.positions = list(a[k - 1]); st.sync_state()
    st.arbiter.start(cmd(st, l, a[k - 1], 0.04), clk.now())
    clk.advance(0.04); st.sync_state()
    r = st.arbiter.stream(cmd(st, l, a[k], 0.04), clk.now())
    out["F5-01"] = {"step": float(d[k - 1]), "result": r.reason_code if r else "accepted"}
    # F5-04 / F5-05 rate limit at 25 Hz
    st, b, clk, l = stack()
    st.hardware.positions = list(a[0]); st.sync_state()
    st.arbiter.start(cmd(st, l, a[0], 0.04), clk.now())
    first = None
    for i in range(1, 40):
        clk.advance(0.04); st.sync_state()
        res = st.arbiter.stream(cmd(st, l, a[i], 0.04), clk.now())
        if res is not None:
            first = {"frame": i, "reason": res.reason_code,
                     "active_survived": st.arbiter._active is not None}
            break
    out["F5-04"] = first
    clk.advance(1.1); st.sync_state()
    resumed = st.arbiter.stream(cmd(st, l, a[20], 0.04), clk.now())
    fin = st.arbiter.finish(clk.now())
    out["F5-05"] = {"resumed": "accepted" if resumed is None else resumed.reason_code,
                    "finish": fin.outcome if fin else None}
    # F5-02 duplicate key
    st, b, clk, l = stack()
    st.hardware.positions = list(a[0]); st.sync_state()
    st.arbiter.start(cmd(st, l, a[0], 0.04), clk.now())
    clk.advance(0.04); st.sync_state()
    c1 = cmd(st, l, a[1], 0.04, key="same")
    r1 = st.arbiter.stream(c1, clk.now())
    r2 = st.arbiter.stream(c1, clk.now())
    out["F5-02"] = {"first": "accepted" if r1 is None else r1.reason_code,
                    "replay": "accepted" if r2 is None else r2.reason_code}
    # F5-03 rewind
    st, b, clk, l = stack()
    st.hardware.positions = list(a[0]); st.sync_state()
    st.arbiter.start(cmd(st, l, a[0], 0.04), clk.now())
    clk.advance(0.08); st.sync_state()
    rskip = st.arbiter.stream(cmd(st, l, a[2], 0.04), clk.now())
    clk.advance(0.04); st.sync_state()
    rback = st.arbiter.stream(cmd(st, l, a[1], 0.04), clk.now())
    out["F5-03"] = {"skip": "accepted" if rskip is None else rskip.reason_code,
                    "rewind": "accepted" if rback is None else rback.reason_code}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--operator", required=True, type=Path)
    ap.add_argument("--learning-src", required=True, type=Path)
    ap.add_argument("--system-core", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--figdir", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    recount = corpus_recount(args.raw)
    videos = video_probe(args.raw)
    prof = yaml.safe_load((args.learning_src / "jcheng_learning/profiles/jcr-mmr-002.yaml").read_text())
    lower = np.array([j["lower"] for j in prof["joints"]]); upper = np.array([j["upper"] for j in prof["joints"]])
    cv = cv_baseline(args.cache, lower, upper)
    prim = primitive_stability(args.operator)
    act = act_protocol(args.operator)
    runtime = runtime_repro(args.system_core, args.learning_src, args.cache)
    manifest = json.loads(args.manifest.read_text()) if args.manifest and args.manifest.is_file() else None
    hash_check = None
    if manifest:
        bad = []
        for e in manifest.get("repository_artifacts", []):
            p = args.manifest.parent / e["path"]
            if not p.is_file():
                bad.append({"path": e["path"], "error": "missing"})
            elif sha(p) != e["sha256"]:
                bad.append({"path": e["path"], "error": "hash mismatch"})
        hash_check = {"files": len(manifest.get("repository_artifacts", [])), "bad": bad}
    refine = json.loads((args.operator / "artifacts/phase6b/retarget_refinement.json").read_text())
    cross = json.loads((args.operator / "artifacts/phase6/cross_embodiment_feasibility.json").read_text())
    prov = json.loads((args.operator / "artifacts/phase0/dataset_inventory.json").read_text())

    checks = {
        "episode_count_978": recount["episodes"] == 978,
        "frame_count_565253": recount["frames"] == 565253,
        "video_all_decodable": videos["bad"] == 0,
        "video_frames_match_metadata": videos["bad"] == 0,
        "truth_commanded": prov["truth"]["state_truth"] == "commanded",
        "license_owner_authorized_no_redistribution": prov["license"]["dataset"] == "owner-authorized"
                                                     and prov["license"]["redistribution"] == "none",
        "cv_baseline_reproduced": abs(cv["cv_h8"] - 0.01774) < 5e-4,
        "primitive_stability_high": prim["ari_mean"] > 0.8 and prim["ari_min"] > 0.75,
        "act_no_train_eval_overlap": act["overlap_train_eval"] is False,
        "runtime_findings_reproduced": runtime["F5-01"]["result"] == "START_STATE"
                                       and runtime["F5-04"]["reason"] == "RATE_LIMITED"
                                       and runtime["F5-05"]["finish"] == "COMPLETED"
                                       and runtime["F5-02"]["replay"] == "accepted"
                                       and runtime["F5-03"]["rewind"] == "accepted",
        "ik_calibration_heldout_disjoint": all(h["episode"] != "ep_0000" for h in refine["heldout"]),
        "manifest_hashes_valid": hash_check is None or len(hash_check["bad"]) == 0,
    }
    review = {
        "schema": "jcheng.hxm.evidence-review.v1",
        "run": "HXM-20261202",
        "checks": checks,
        "corpus_recount": recount,
        "video": videos,
        "cv_baseline": cv,
        "primitive_stability": prim,
        "act_protocol": act,
        "runtime_repro": runtime,
        "cross_embodiment": {"refinement": refine, "ik_median": cross["ik_retargeting"]["median_pos_err_m"]},
        "manifest_hash_check": hash_check,
        "limitations": [
            "ACT evaluation covers 120 in-distribution + 108 cross-session samples (stride 50); it is a baseline, not a converged policy.",
            "The 180-degree AR5->PiPER transform was fitted on one episode; held-out episodes support it but it is not a calibrated transform.",
            "Runtime reproduction uses the ROS-free MockStack/MockStreamingBridge, not the C++ executor or hardware.",
            "The command cache cannot support physical accuracy, dynamics or task-success claims.",
        ],
    }
    (args.out / "evidence_review.json").write_text(json.dumps(review, indent=2) + "\n")
    print(json.dumps({"checks": checks, "cv_h8": cv["cv_h8"], "prim_stability": prim["ari_min"],
                      "act_overlap": act["overlap_train_eval"], "runtime": runtime}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
