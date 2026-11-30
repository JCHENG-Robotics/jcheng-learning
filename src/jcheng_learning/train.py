"""M2 offline training entry points.

``rehearsal`` wraps the official ``lerobot-train`` on a short run and records a
reproducible train record. ``formal`` runs a pre-registered M2 configuration:
it refuses to start without a frozen split and a pinned dataset root hash, and
records both the train and validation exports.

Neither path trains on the robot or promotes a policy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .errors import DatasetError, JchengError, UsageError
from .formal import formal_plan, train_formal
from .io.hashing import file_sha256
from .lerobot import LeRobotV3Reader
from .provenance import git_info, lock_sha256
from .training import (
    checkpoint_dir,
    checkpoint_hashes,
    package_version,
    run_lerobot_train,
)
from .version import __version__


def train_rehearsal(
    *,
    train_root: Path,
    out: Path,
    steps: int = 20,
    batch_size: int = 8,
    grad_accum: int = 1,
    seed: int = 0,
    policy_path: str = "lerobot/smolvla_base",
    timeout_s: int = 900,
) -> dict[str, Any]:
    if steps < 1 or batch_size < 1 or grad_accum < 1:
        raise UsageError("steps, batch_size and grad_accum must be positive")
    reader = LeRobotV3Reader(train_root)
    dataset_id = train_root.name
    provenance_path = train_root / "jcheng" / "provenance.json"
    if provenance_path.is_file():
        try:
            dataset_id = json.loads(provenance_path.read_text(encoding="utf-8"))["dataset_id"]
        except (json.JSONDecodeError, KeyError):
            pass
    out = Path(out)
    if out.exists():
        raise DatasetError(f"output already exists: {out}")
    run = run_lerobot_train(
        train_root=train_root,
        out=out,
        steps=steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        seed=seed,
        policy_path=policy_path,
        job_name="m2-rehearsal",
        dataset_repo_id=f"local/{dataset_id}",
        policy_repo_id="local/m2-rehearsal",
        timeout_s=timeout_s,
    )
    commit, dirty = git_info()
    record: dict[str, Any] = {
        "schema": "jcheng.m2.train-record.v1",
        "mode": "rehearsal",
        "tool": {
            "jcheng_learning": __version__,
            "lerobot": package_version("lerobot"),
            "torch": package_version("torch"),
            "git_commit": commit,
            "git_dirty": dirty,
            "lock_sha256": lock_sha256(),
            "python": sys.version.split()[0],
        },
        "dataset": {
            "dataset_id": dataset_id,
            "root": str(train_root),
            "info_sha256": file_sha256(train_root / "meta" / "info.json"),
            "profile": reader.robot_type,
            "episodes": reader.total_episodes,
            "frames": reader.total_frames,
            "cameras": run["cameras"],
        },
        "run": {
            "command": run["command"],
            "steps": steps,
            "micro_steps": steps,
            "optimizer_steps": steps // grad_accum,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "seed": seed,
            "policy_path": policy_path,
            "empty_cameras": run["empty_cameras"],
            "rename_map": run["rename_map"],
            "started_at": run["started_at"],
            "duration_s": run["duration_s"],
            "returncode": run["returncode"],
            "log": run["log"],
        },
    }
    if run["returncode"] != 0:
        record["result"] = "fail"
        record["error"] = run["error"]
        _write_record(out, record)
        raise DatasetError(
            f"training rehearsal failed with exit {run['returncode']}; "
            f"see {run['log']}"
        )
    checkpoint = checkpoint_dir(out, steps)
    record["result"] = "pass"
    record["checkpoint"] = {
        "path": str(checkpoint),
        "files": checkpoint_hashes(checkpoint),
    }
    _write_record(out, record)
    return record


def _write_record(out: Path, record: dict[str, Any]) -> None:
    (Path(out) / "train-record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _cmd_rehearsal(args: argparse.Namespace) -> int:
    if args.steps is not None and args.updates is not None:
        raise UsageError("use either --steps (micro-batches) or --updates, not both")
    steps = (
        args.updates * args.grad_accum
        if args.updates is not None
        else (args.steps if args.steps is not None else 20)
    )
    record = train_rehearsal(
        train_root=Path(args.train),
        out=Path(args.out),
        steps=steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seed=args.seed,
        policy_path=args.policy,
    )
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


def _cmd_formal(args: argparse.Namespace) -> int:
    if args.dry_run:
        plan = formal_plan(
            config_path=Path(args.config),
            dataset_root=Path(args.dataset_root),
            work_dir=Path(args.work_dir) if args.work_dir else None,
            verify=not args.no_verify,
        )
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if not args.work_dir or not args.out:
        raise UsageError("formal training requires --work-dir and --out")
    record = train_formal(
        config_path=Path(args.config),
        dataset_root=Path(args.dataset_root),
        work_dir=Path(args.work_dir),
        out=Path(args.out),
        verify=not args.no_verify,
        timeout_s=args.timeout_s,
        reuse_exports=args.reuse_exports,
    )
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jcheng-train")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    rehearsal = sub.add_parser("rehearsal", help="short official LeRobot training run")
    rehearsal.add_argument("--train", required=True, help="LeRobot v3 dataset root")
    rehearsal.add_argument("--out", required=True)
    rehearsal.add_argument(
        "--steps", type=int, default=None,
        help="micro-batches (LeRobot semantics); prefer --updates",
    )
    rehearsal.add_argument(
        "--updates", type=int, default=None,
        help="optimizer updates; converted to micro-batches = updates * grad-accum",
    )
    rehearsal.add_argument("--batch-size", type=int, default=8)
    rehearsal.add_argument("--grad-accum", type=int, default=1)
    rehearsal.add_argument("--seed", type=int, default=0)
    rehearsal.add_argument("--policy", default="lerobot/smolvla_base")
    rehearsal.set_defaults(func=_cmd_rehearsal)

    formal = sub.add_parser(
        "formal", help="pre-registered M2 run over a native dataset"
    )
    formal.add_argument("--config", required=True, help="train-config v1 YAML")
    formal.add_argument(
        "--dataset-root", required=True, help="accepted native dataset root"
    )
    formal.add_argument(
        "--work-dir",
        default=None,
        help="LeRobot export directory (must be empty unless --reuse-exports)",
    )
    formal.add_argument("--out", default=None, help="artifact directory")
    formal.add_argument(
        "--dry-run",
        action="store_true",
        help="validate config, dataset and split; do not export or train",
    )
    formal.add_argument(
        "--no-verify",
        action="store_true",
        help="skip the full SHA256SUMS re-hash (not acceptance evidence)",
    )
    formal.add_argument(
        "--timeout-s", type=int, default=43200, help="training timeout (default 12 h)"
    )
    formal.add_argument(
        "--reuse-exports",
        action="store_true",
        help="reuse validated LeRobot exports in --work-dir (resume after a failed run)",
    )
    formal.set_defaults(func=_cmd_formal)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except JchengError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
