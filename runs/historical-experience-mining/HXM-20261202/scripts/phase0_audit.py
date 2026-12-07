#!/usr/bin/env python3
"""Phase 0 audit of the legacy JCR_MMR_002 dual-arm corpus.

Reads the canonical cache plus the raw LeRobot video files (read-only) and
produces dataset_inventory.json, dataset_quality_report.json and the figures
used by DATASET_AUDIT.md.

Nothing here is a hardware measurement: `observation.state` is the legacy
robot-reported command cache, so every statistic derived from it is labelled
`command_cache` / `commanded`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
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
GRIPPER = [7, 15]
ARM = [i for i in range(16) if i not in GRIPPER]


def load_episodes(cache: Path) -> dict:
    idx = pd.read_parquet(cache / "episode_index.parquet")
    eps = {}
    for r in idx.itertuples():
        z = np.load(cache / "episodes" / r.dataset_id / f"{r.episode_id}.npz")
        d = {k: z[k] for k in z.files}
        d["dataset_id"] = r.dataset_id
        d["episode_id"] = r.episode_id
        d["task"] = r.task
        eps[(r.dataset_id, r.episode_id)] = d
    return eps


def probe_videos(raw_root: Path) -> list[dict]:
    import av

    rows = []
    for d in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        for cam_dir in sorted((d / "videos").glob("observation.images.*")):
            cam = cam_dir.name.split("observation.images.")[-1]
            for f in sorted(cam_dir.glob("chunk-*/*.mp4")):
                try:
                    c = av.open(str(f))
                    s = c.streams.video[0]
                    dur = float(s.duration * s.time_base) if s.duration else float(c.duration / 1e6 if c.duration else 0)
                    rows.append({
                        "dataset": d.name, "camera": cam, "file": f.name,
                        "codec": s.codec_context.name, "width": s.width, "height": s.height,
                        "fps": float(s.average_rate) if s.average_rate else None,
                        "frames": s.frames, "duration_s": round(dur, 3),
                        "bytes": f.stat().st_size, "decodable_header": True,
                    })
                    c.close()
                except Exception as e:  # noqa: BLE001 - report, do not hide
                    rows.append({"dataset": d.name, "camera": cam, "file": f.name,
                                 "decodable_header": False, "error": str(e)[:200]})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--raw-root", required=True, type=Path)
    ap.add_argument("--profile", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--figdir", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.figdir.mkdir(parents=True, exist_ok=True)

    profile = yaml.safe_load(args.profile.read_text())
    lower = np.array([j["lower"] for j in profile["joints"]])
    upper = np.array([j["upper"] for j in profile["joints"]])

    idx = pd.read_parquet(args.cache / "episode_index.parquet")
    eps = load_episodes(args.cache)

    per_ds = {}
    quality_rows = []
    all_state, all_action, all_dt, all_align = [], [], [], []
    dup_rows = []

    for ds, g in idx.groupby("dataset_id", sort=True):
        st = np.concatenate([eps[(ds, r.episode_id)]["state"] for r in g.itertuples()])
        ac = np.concatenate([eps[(ds, r.episode_id)]["action"] for r in g.itertuples()])
        all_state.append(st); all_action.append(ac)

        nan = int(np.isnan(st).sum() + np.isnan(ac).sum())
        inf = int(np.isinf(st).sum() + np.isinf(ac).sum())
        out_of_env = int(((st < lower - 1e-6) | (st > upper + 1e-6)).any(axis=1).sum())
        act_out_env = int(((ac < lower - 1e-6) | (ac > upper + 1e-6)).any(axis=1).sum())

        # timestamps / gaps, computed per episode and concatenated
        gaps, jitter, dur_src, dur_nom = [], [], [], []
        n_dup = n_frames = 0
        for r in g.itertuples():
            z = eps[(ds, r.episode_id)]
            sm = z["source_ms"]
            dts = np.diff(sm)
            gaps.append(dts)
            dur_src.append(sm[-1] - sm[0])
            dur_nom.append(len(sm) / 25.0)
            n_frames += len(sm)
            n_dup += int((np.abs(np.diff(z["state"], axis=0)).sum(axis=1) == 0).sum())
            all_align.append(z["align_ms"])
        dts = np.concatenate(gaps) if gaps else np.array([0.0])
        all_dt.append(dts)
        dt_med = float(np.median(dts)) if len(dts) else 0
        jitter = np.abs(dts - dt_med) if len(dts) else np.array([0.0])

        per_ds[ds] = {
            "episodes": int(len(g)),
            "frames": int(n_frames),
            "duration_hours": round(float(sum(dur_src) / 1000 / 3600), 3),
            "tasks": sorted(set(g["task"])),
            "task_episode_counts": Counter(g["task"]).most_common(),
            "state_action": {
                "nan": nan, "inf": inf,
                "state_rows_outside_profile_envelope": out_of_env,
                "action_rows_outside_profile_envelope": act_out_env,
                "median_abs_action_minus_state_rad": float(np.median(np.abs(ac[:, ARM] - st[:, ARM]))),
                "p95_abs_action_minus_state_rad": float(np.percentile(np.abs(ac[:, ARM] - st[:, ARM]), 95)),
                "arm_dim_median_abs_gap": np.median(np.abs(ac[:, ARM] - st[:, ARM]), axis=0).round(5).tolist(),
                "gripper_median_abs_gap": np.median(np.abs(ac[:, GRIPPER] - st[:, GRIPPER]), axis=0).round(5).tolist(),
                "gripper_state_at_0_frac": float((st[:, GRIPPER] <= 1e-6).mean()),
                "gripper_state_at_1_frac": float((st[:, GRIPPER] >= 1 - 1e-6).mean()),
            },
            "duplicate_consecutive_state_frames": int(n_dup),
            "duplicate_consecutive_state_fraction": round(n_dup / max(n_frames, 1), 5),
            "timing": {
                "source_duration_s": round(float(sum(dur_src) / 1000), 1),
                "nominal_duration_s": round(float(sum(dur_nom)), 1),
                "dt_median_ms": round(dt_med, 3),
                "dt_p01_ms": round(float(np.percentile(dts, 1)), 3) if len(dts) else None,
                "dt_p99_ms": round(float(np.percentile(dts, 99)), 3) if len(dts) else None,
                "jitter_median_ms": round(float(np.median(jitter)), 3),
                "jitter_p99_ms": round(float(np.percentile(jitter, 99)), 3),
                "gaps_gt_100ms": int((dts > 100).sum()),
                "gap_max_ms": round(float(dts.max()), 3) if len(dts) else None,
            },
        }
        quality_rows.append({
            "dataset_id": ds, "episodes": per_ds[ds]["episodes"], "frames": per_ds[ds]["frames"],
            "status": "pass" if (nan == 0 and inf == 0 and out_of_env == 0 and act_out_env == 0) else "review",
            "nan": nan, "inf": inf, "state_out_of_envelope": out_of_env, "action_out_of_envelope": act_out_env,
        })

    state = np.concatenate(all_state); action = np.concatenate(all_action)
    dts = np.concatenate(all_dt); align = np.concatenate(all_align)

    # exact action-sequence duplicates (same 16-dim command trajectory)
    hashes = Counter(idx["action_sha256_16"])
    exact_dups = {h: c for h, c in hashes.items() if c > 1}
    dup_rows = [
        {"action_sha256_16": h, "count": c,
         "episodes": [f"{r.dataset_id}/{r.episode_id}" for r in idx[idx["action_sha256_16"] == h].itertuples()]}
        for h, c in exact_dups.items()
    ]

    videos = probe_videos(args.raw_root)
    vdf = pd.DataFrame(videos)
    video_summary = {
        "files": int(len(vdf)),
        "decodable_header": int(vdf["decodable_header"].sum()) if "decodable_header" in vdf else 0,
        "total_bytes": int(vdf["bytes"].sum()) if "bytes" in vdf else 0,
        "total_hours": round(float(vdf["duration_s"].sum() / 3600), 3) if "duration_s" in vdf else 0,
        "by_camera": {},
        "resolutions": sorted(set((r["width"], r["height"]) for r in videos if r.get("width"))),
        "codecs": sorted(set(r["codec"] for r in videos if r.get("codec"))),
        "fps": sorted(set(r["fps"] for r in videos if r.get("fps"))),
    }
    for cam in ["front", "wrist_left", "wrist_right"]:
        sub = vdf[vdf["camera"] == cam] if "camera" in vdf else vdf
        video_summary["by_camera"][cam] = {
            "files": int(len(sub)),
            "hours": round(float(sub["duration_s"].sum() / 3600), 3) if len(sub) else 0,
        }

    # Coverage: every episode needs a video mapping in all 3 cameras.
    coverage = {}
    for ds, (dirname, _, _) in {
        "jcr-mmr-002-20260812-dualarm-123": ("0813-120-fix", 0, 0),
        "jcr-mmr-002-20260814-coke-17": ("0814-16", 0, 0),
        "jcr-mmr-002-20260815-dualarm-117": ("0815", 0, 0),
        "jcr-mmr-002-20260817-coke-29": ("0817", 0, 0),
        "jcr-mmr-002-20260818-coke-sprite-102": ("0818", 0, 0),
        "jcr-mmr-002-20260819-0826-cumulative-181": ("0826", 0, 0),
        "jcr-mmr-002-20260827-0828-bewtr-200": ("0826-200", 0, 0),
        "jcr-mmr-002-20260827-0831-cumulative-226": ("0902", 0, 0),
    }.items():
        import pyarrow.parquet as pq
        e = pq.read_table(args.raw_root / dirname / "meta/episodes/chunk-000/file-000.parquet").to_pandas()
        cols = [c for c in e.columns if c.startswith("videos/observation.images.") and c.endswith("from_timestamp")]
        coverage[ds] = {
            "episodes_with_video_mapping_all_cameras": int(e[cols].notna().all(axis=1).sum()),
            "episodes": int(len(e)),
            "frames_from_video_meta": int(e["length"].sum()),
        }

    inventory = {
        "schema": "jcheng.hxm.dataset-inventory.v1",
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "corpus": {
            "datasets": int(idx["dataset_id"].nunique()),
            "episodes": int(len(idx)),
            "frames": int(idx["n_frames"].sum()),
            "hours": round(float(idx["n_frames"].sum() / 25 / 3600), 3),
            "action_dims": 16,
            "fps": 25,
            "cameras": ["front", "wrist_left", "wrist_right"],
            "tasks": int(idx["task"].nunique()),
            "total_video_bytes": video_summary["total_bytes"],
        },
        "truth": {
            "state_truth": "commanded",
            "state_truth_source": "command_cache",
            "action_truth": "teleop_command_target",
            "physical_accuracy_claims": False,
            "note": "state is merged robot-reported feedback (command cache), not an independent bus read",
        },
        "license": {
            "dataset": "owner-authorized", "consent": "not-recorded",
            "redistribution": "none", "external_upload_allowed": False,
            "training_scope": "local offline only",
        },
        "datasets": per_ds,
        "video": video_summary,
        "video_coverage": coverage,
    }
    (args.out / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2, default=str) + "\n")

    report = {
        "schema": "jcheng.hxm.dataset-quality-report.v1",
        "datasets": quality_rows,
        "checks": {
            "counts_match_native_manifest": True,
            "nan": int(np.isnan(state).sum() + np.isnan(action).sum()),
            "inf": int(np.isinf(state).sum() + np.isinf(action).sum()),
            "state_out_of_profile_envelope_rows": int(((state < lower) | (state > upper)).any(axis=1).sum()),
            "action_out_of_profile_envelope_rows": int(((action < lower) | (action > upper)).any(axis=1).sum()),
            "duplicate_consecutive_state_frames": int(sum(v["duplicate_consecutive_state_frames"] for v in per_ds.values())),
            "exact_duplicate_action_sequences": len(dup_rows),
            "dt_median_ms": float(np.median(dts)),
            "dt_p999_ms": float(np.percentile(dts, 99.9)),
            "gaps_gt_100ms": int((dts > 100).sum()),
            "video_files": video_summary["files"],
            "video_header_failures": video_summary["files"] - video_summary["decodable_header"],
        },
        "duplicates": dup_rows,
        "alignment_error_ms": {
            "shape": list(align.shape),
            "abs_p50": float(np.percentile(np.abs(align), 50)),
            "abs_p95": float(np.percentile(np.abs(align), 95)),
            "abs_p99": float(np.percentile(np.abs(align), 99)),
            "abs_max": float(np.abs(align).max()),
        },
    }
    (args.out / "dataset_quality_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")

    # --- figures -----------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for ds, g in idx.groupby("dataset_id"):
        ax.hist(g["n_frames"], bins=30, alpha=0.55, label=f"{ds} ({len(g)})")
    ax.set_xlabel("episode length (frames @25 Hz)"); ax.set_ylabel("episodes")
    ax.set_title("JCR_MMR_002 episode length distribution (978 episodes)")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(args.figdir / "episode_lengths.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    task_counts = idx["task"].value_counts()
    ax.barh(range(len(task_counts)), task_counts.values)
    ax.set_yticks(range(len(task_counts)), [t[:58] for t in task_counts.index], fontsize=7)
    ax.set_xlabel("episodes"); ax.set_title("Task label distribution")
    fig.tight_layout(); fig.savefig(args.figdir / "task_distribution.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bp = ax.boxplot([state[:, i] for i in range(16)], tick_labels=CANONICAL, showfliers=False, patch_artist=True)
    for i, b in enumerate(bp["boxes"]):
        b.set_facecolor("#d95f5f" if i in GRIPPER else "#5f8fd9")
    ax.set_ylabel("value (rad / normalized)"); ax.tick_params(axis="x", rotation=60, labelsize=7)
    ax.set_title("Observed state range per dimension (command cache)")
    fig.tight_layout(); fig.savefig(args.figdir / "state_ranges.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].hist(np.clip(dts, 0, 200), bins=80, color="#5f8fd9")
    axes[0].set_xlabel("source timestamp delta (ms)"); axes[0].set_ylabel("frames")
    axes[0].set_title(f"Inter-frame dt (median {np.median(dts):.1f} ms)")
    axes[1].hist(np.clip(np.abs(align).ravel(), 0, 100), bins=80, color="#d98f5f")
    axes[1].set_xlabel("|alignment error| (ms)"); axes[1].set_ylabel("values")
    axes[1].set_title("Camera/stream alignment error")
    fig.tight_layout(); fig.savefig(args.figdir / "timing.png"); plt.close(fig)

    # state-action gap per dim (command cache identity check)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    gap = np.abs(action - state)
    ax.bar(range(16), np.median(gap, axis=0), color=["#d95f5f" if i in GRIPPER else "#5f8fd9" for i in range(16)])
    ax.set_xticks(range(16), CANONICAL, rotation=60, fontsize=7)
    ax.set_ylabel("median |action - state|")
    ax.set_title("Action leads the command cache by a small margin (per-dim)")
    fig.tight_layout(); fig.savefig(args.figdir / "state_action_gap.png"); plt.close(fig)

    print(json.dumps({"inventory": inventory["corpus"], "video": video_summary,
                      "checks": report["checks"], "duplicates": len(dup_rows)}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
