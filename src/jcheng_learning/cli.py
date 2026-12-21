"""Command-line entry point for offline dataset work.

M1/S1 exposes ``synth``, ``inspect``, ``hash`` and ``profile``. Validation,
import and export are added in S2–S4 behind the same error/exit-code contract.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .errors import DatasetError, InconclusiveError, JchengError, UsageError
from .io.paths import resolve_member
from .io.yaml_io import load_yaml
from .lerobot import import_lerobot_v3
from .lerobot.legacy_dualarm import import_legacy_dualarm_v3
from .lerobot.own_real import import_own_real_v3
from .lerobot.export import export_native_dataset
from .native.reader import NativeDatasetReader
from .profiles import list_profiles, load_profile
from .qc import write_qc_decision, write_qc_plan
from .qc_bridge import bridge_studio_reviews
from .report import render_markdown
from .synthetic import generate
from .validate import validate_dataset
from .version import __version__


def _parse_size(text: str) -> tuple[int, int]:
    try:
        width, height = text.lower().split("x", 1)
        return int(width), int(height)
    except ValueError as exc:
        raise UsageError(f"invalid image size {text!r}; expected WxH") from exc


def _cmd_profile(args: argparse.Namespace) -> int:
    if args.action == "list":
        for profile_id in list_profiles():
            print(profile_id)
        return 0
    profile = load_profile(args.profile_id)
    print(
        json.dumps(
            {
                "id": profile.id,
                "version": profile.version,
                "dof": profile.dof,
                "has_gripper": profile.has_gripper,
                "state_spaces": [space.id for space in profile.state_spaces],
                "action_spaces": [space.id for space in profile.action_spaces],
                "cameras": [camera.key for camera in profile.cameras],
                "capabilities": profile.capabilities,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_synth(args: argparse.Namespace) -> int:
    image_size = _parse_size(args.image_size) if args.image_size else None
    root, digest = generate(
        root=Path(args.out),
        profile_id=args.profile,
        episodes=args.episodes,
        frames=args.frames,
        fps=args.fps,
        seed=args.seed,
        created_at=args.created_at,
        image_size=image_size,
    )
    print(f"dataset: {root}")
    print(f"root_sha256: {digest}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    reader = NativeDatasetReader(Path(args.dataset))
    manifest = reader.manifest
    episodes = list(reader.episodes())
    print(
        json.dumps(
            {
                "dataset_id": reader.dataset_id,
                "source_class": manifest.get("source_class"),
                "profile": manifest.get("robot", {}).get("adapter_id"),
                "episodes": len(episodes),
                "frames": sum(len(episode.frames) for episode in episodes),
                "tasks": manifest.get("tasks", []),
                "root_sha256": reader.root_hash,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_hash(args: argparse.Namespace) -> int:
    reader = NativeDatasetReader(Path(args.dataset))
    print(reader.root_hash)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    root = Path(args.dataset)
    if args.profile:
        reader = NativeDatasetReader(root, verify=False)
        actual = str(reader.manifest.get("robot", {}).get("adapter_id"))
        if actual != args.profile:
            raise DatasetError(f"dataset profile is {actual!r}, not {args.profile!r}")
    report = validate_dataset(root, workers=args.workers)
    payload = report.to_dict()
    if args.report:
        target = Path(args.report)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        summary = payload["summary"]
        print(
            f"result: {summary['result']}  errors={summary['errors']} "
            f"warnings={summary['warnings']} inconclusive={summary['inconclusive']} "
            f"skipped={summary['skipped']}"
        )
        for check in payload["checks"]:
            if check["status"] in {"fail", "inconclusive"}:
                print(f"{check['id']} {check['status']}: {check['message']}")
    result = payload["summary"]["result"]
    if result == "fail":
        raise DatasetError("dataset rejected")
    if result == "inconclusive":
        raise InconclusiveError("dataset validation is inconclusive")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    report = validate_dataset(Path(args.dataset))
    print(json.dumps(report.to_dict()["features"], indent=2, sort_keys=True))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    try:
        payload = json.loads(Path(args.report).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"invalid report JSON: {exc}") from exc
    if payload.get("schema") != "jcheng.dataset-quality-report.v1":
        raise DatasetError("unsupported report schema")
    if args.format == "md":
        print(render_markdown(payload), end="")
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def _cmd_import(args: argparse.Namespace) -> int:
    if args.format != "lerobot":
        raise UsageError("only --format lerobot is implemented in S3")
    if args.source_class == "own-real":
        root, digest = import_own_real_v3(
            source=Path(args.source),
            profile_id=args.profile,
            out=Path(args.out),
            operator_session_id=args.operator_session_id or "",
            authorization_ref=args.authorization_ref or "",
            license=args.license,
            consent=args.consent,
            session_mapping=args.session_mapping,
            mapping_sha256=args.mapping_sha256,
            task_override=args.task,
            outcome=args.outcome,
            include_images=not args.no_images,
            dedup_images=args.dedup_images,
            source_history=Path(args.source_history) if args.source_history else None,
            image_workers=args.image_workers,
            created_at=args.created_at,
            dataset_id=args.dataset_id,
        )
    else:
        if args.session_mapping is not None or args.mapping_sha256 is not None:
            raise UsageError("session mapping options require own-real")
        if args.source_history or args.image_workers != 1:
            raise UsageError("--source-history and --image-workers require own-real")
        root, digest = import_lerobot_v3(
            source=Path(args.source),
            profile_id=args.profile,
            source_class=args.source_class,
            out=Path(args.out),
            repo_id=args.repo_id,
            revision=args.revision,
            license=args.license,
            public=args.public,
            include_images=not args.no_images,
            created_at=args.created_at,
            dataset_id=args.dataset_id,
        )
    print(f"dataset: {root}")
    print(f"root_sha256: {digest}")
    return 0


def _cmd_import_legacy_dualarm(args: argparse.Namespace) -> int:
    root, digest = import_legacy_dualarm_v3(
        source=Path(args.source),
        out=Path(args.out),
        profile_id=args.profile,
        dataset_id=args.dataset_id,
        include_images=args.images,
        dedup_images=args.dedup_images,
        drop_startup_frames=args.drop_startup_frames,
        episodes=args.episodes,
        max_episodes=args.max_episodes,
        task_override=args.task,
        operator_session_id=args.operator_session_id,
        authorization_ref=args.authorization_ref,
        catalog_dataset_id=args.catalog_dataset_id,
        origin_catalog=args.origin_catalog,
        source_revision=args.source_revision,
        calibration_source=args.calibration_source,
        license=args.license,
        consent=args.consent,
        created_at=args.created_at,
    )
    print(f"dataset: {root}")
    print(f"root_sha256: {digest}")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    if args.to != "lerobot":
        raise UsageError("only --to lerobot is implemented")
    source = Path(args.dataset)
    if args.fps is not None:
        manifest_path = resolve_member(source, "dataset.yaml")
        try:
            fps = int(load_yaml(manifest_path)["timing"]["nominal_fps"])
        except (KeyError, OSError, TypeError, ValueError) as exc:
            raise DatasetError(f"cannot read nominal FPS from {manifest_path}: {exc}") from exc
        if args.fps != fps:
            raise UsageError(f"--fps {args.fps} != dataset fps {fps}; resampling is not implemented")
    episodes = (
        [item.strip() for item in args.episodes.split(",") if item.strip()]
        if args.episodes
        else None
    )
    result = export_native_dataset(
        source,
        Path(args.out),
        mode=args.mode,
        include_images=not args.no_images,
        sample_policy=args.sample_policy,
        episodes=episodes,
        qc_selection=args.qc_selection,
    )
    print(f"export: {result.root}")
    print(
        f"episodes={result.episodes} frames={result.frames} "
        f"dropped={result.dropped_frames} lerobot={result.lerobot_version}"
    )
    return 0


def _cmd_qc_plan(args: argparse.Namespace) -> int:
    write_qc_plan(
        Path(args.dataset), args.out,
        sample_size=args.sample_size,
        max_failure_percent=args.max_failure_percent,
    )
    print(f"QC plan: {args.out}")
    return 0


def _cmd_qc_decide(args: argparse.Namespace) -> int:
    status = write_qc_decision(Path(args.dataset), args.plan, args.reviews, args.out)
    print(f"QC decision: {status} ({args.out})")
    if status == "pending_reviews":
        raise InconclusiveError("QC sample still needs operator reviews")
    if status == "rejected":
        raise DatasetError("QC rejected the batch")
    return 0


def _cmd_qc_bridge(args: argparse.Namespace) -> int:
    report = bridge_studio_reviews(
        args.snapshot, args.plan, args.mapping, args.out, args.report,
    )
    counts = report["counts"]
    print(
        f"QC bridge: {report['status']} "
        f"({counts['reviews']} reviews, {counts['pending']} pending; {args.report})"
    )
    if report["status"] == "blocked":
        codes = ", ".join(sorted({item["code"] for item in report["blockers"]}))
        raise DatasetError(f"Studio review bridge blocked: {codes}")
    return 0


def _append_option(argv: list[str], flag: str, value) -> None:
    if value is not None:
        argv.extend([flag, str(value)])


def _cmd_annot_annotate(args: argparse.Namespace) -> int:
    from .annot.annotate import main as annotate_main

    argv: list[str] = []
    _append_option(argv, "--config", args.config)
    argv.extend(["--camera", args.camera])
    _append_option(argv, "--only-episodes", args.only_episodes)
    if args.limit_model_frames:
        _append_option(argv, "--limit-model-frames", args.limit_model_frames)
    return int(annotate_main(argv) or 0)


def _cmd_annot_assemble(args: argparse.Namespace) -> int:
    from .annot.assemble import main as assemble_main

    argv: list[str] = []
    _append_option(argv, "--config", args.config)
    return int(assemble_main(argv) or 0)


def _cmd_annot_qa(args: argparse.Namespace) -> int:
    from .annot.qa import main as qa_main

    argv: list[str] = []
    _append_option(argv, "--config", args.config)
    _append_option(argv, "--only-episodes", args.only_episodes)
    return int(qa_main(argv) or 0)


def _cmd_annot_audit(args: argparse.Namespace) -> int:
    from .annot.audit import main as audit_main

    argv: list[str] = []
    _append_option(argv, "--config", args.config)
    _append_option(argv, "--dataset-root", args.dataset_root)
    _append_option(argv, "--annot-dir", args.annot_dir)
    _append_option(argv, "--brands", args.brands)
    _append_option(argv, "--fps", args.fps)
    _append_option(argv, "--top-strip-y1", args.top_strip_y1)
    for flag, value in (
        ("--image-size", args.image_size),
        ("--shelf-band", args.shelf_band),
        ("--start-window", args.start_window),
        ("--end-window", args.end_window),
    ):
        if value is not None:
            argv.extend([flag, *(str(item) for item in value)])
    _append_option(argv, "--min-support", args.min_support)
    _append_option(argv, "--close-hi", args.close_hi)
    _append_option(argv, "--close-lo", args.close_lo)
    _append_option(argv, "--close-hold", args.close_hold)
    if args.verify_videos:
        argv.append("--verify-videos")
    _append_option(argv, "--json", args.json)
    if args.no_report:
        argv.append("--no-report")
    return int(audit_main(argv) or 0)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jcheng-dataset")
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    profile = subparsers.add_parser("profile", help="list or show robot profiles")
    profile.add_argument("action", choices=["list", "show"])
    profile.add_argument("profile_id", nargs="?")
    profile.set_defaults(func=_cmd_profile)

    synth = subparsers.add_parser("synth", help="generate deterministic synthetic data")
    synth.add_argument("--profile", required=True)
    synth.add_argument("--out", required=True)
    synth.add_argument("--episodes", type=int, default=3)
    synth.add_argument("--frames", type=int, default=40)
    synth.add_argument("--fps", type=int, default=10)
    synth.add_argument("--seed", type=int, default=0)
    synth.add_argument("--created-at", default="2026-01-01T00:00:00+08:00")
    synth.add_argument("--image-size", default="64x48", help="WxH")
    synth.set_defaults(func=_cmd_synth)

    inspect = subparsers.add_parser("inspect", help="summarize a native dataset")
    inspect.add_argument("dataset")
    inspect.set_defaults(func=_cmd_inspect)

    hash_cmd = subparsers.add_parser("hash", help="print the dataset root hash")
    hash_cmd.add_argument("dataset")
    hash_cmd.set_defaults(func=_cmd_hash)

    validate = subparsers.add_parser("validate", help="validate a native dataset")
    validate.add_argument("dataset")
    validate.add_argument("--profile", default=None)
    validate.add_argument("--report", default=None)
    validate.add_argument("--workers", type=int, default=1, help="parallel episode checks (1..64)")
    validate.add_argument("--json", action="store_true")
    validate.set_defaults(func=_cmd_validate)

    stats = subparsers.add_parser("stats", help="print feature statistics")
    stats.add_argument("dataset")
    stats.set_defaults(func=_cmd_stats)

    import_cmd = subparsers.add_parser("import", help="import a LeRobot v3 dataset")
    import_cmd.add_argument("source")
    import_cmd.add_argument("--format", choices=["lerobot"], default="lerobot")
    import_cmd.add_argument("--profile", required=True)
    import_cmd.add_argument("--source-class", choices=["public-real", "simulation", "own-real"], required=True)
    import_cmd.add_argument("--out", required=True)
    import_cmd.add_argument("--repo-id", default=None)
    import_cmd.add_argument("--revision", default=None)
    import_cmd.add_argument("--license", default=None)
    import_cmd.add_argument("--public", action="store_true")
    import_cmd.add_argument("--no-images", action="store_true")
    import_cmd.add_argument(
        "--dedup-images",
        action="store_true",
        help="compatibility flag; repeated images are always marked, no rows dropped",
    )
    import_cmd.add_argument("--source-history", help="own-real upstream history JSON bound to input files")
    import_cmd.add_argument("--image-workers", type=int, default=1, help="own-real PNG encoder threads (1..64)")
    import_cmd.add_argument("--created-at", default=None)
    import_cmd.add_argument("--dataset-id", default=None)
    import_cmd.add_argument("--operator-session-id", default=None)
    import_cmd.add_argument("--authorization-ref", default=None)
    import_cmd.add_argument("--session-mapping", type=Path, help="own-real PiPER mapping JSON")
    import_cmd.add_argument("--mapping-sha256", help="expected sha256:<hex> of the mapping file")
    import_cmd.add_argument("--consent", default=None)
    import_cmd.add_argument("--task", default=None)
    import_cmd.add_argument("--outcome", choices=["success", "failure", "unknown", "aborted"], default="unknown")
    import_cmd.set_defaults(func=_cmd_import)

    legacy = subparsers.add_parser(
        "import-legacy-dualarm",
        help="import a 2026-08/09 JCR-MMR-002 dual-arm LeRobot v3 export into the native store",
    )
    legacy.add_argument("source")
    legacy.add_argument("--out", required=True)
    legacy.add_argument("--profile", default="jcr-mmr-002")
    legacy.add_argument("--dataset-id", default=None)
    legacy.add_argument("--images", action="store_true", help="decode the three video streams to PNG")
    legacy.add_argument(
        "--dedup-images",
        action="store_true",
        help="compatibility flag; repeated images are always marked, no rows dropped",
    )
    legacy.add_argument(
        "--drop-startup-frames",
        type=int,
        default=0,
        help="drop N leading frames per episode (teleop startup transients)",
    )
    legacy.add_argument("--episodes", default=None, help="comma list/ranges, e.g. 0,2,5-7")
    legacy.add_argument("--max-episodes", type=int, default=None)
    legacy.add_argument("--task", default=None)
    legacy.add_argument("--operator-session-id", default="legacy-dualarm-2026-08")
    legacy.add_argument("--authorization-ref", default="A17-olddatasets-2026-12-02")
    legacy.add_argument("--catalog-dataset-id", default=None)
    legacy.add_argument(
        "--origin-catalog",
        default="phase0-audit/A17-olddatasets-2026-12-02/catalog.yaml",
        help="audit catalog path recorded in provenance (A17 legacy or A18 OwnerTeleop)",
    )
    legacy.add_argument(
        "--source-revision",
        default=None,
        help="upstream revision tag (default a17-<folder>)",
    )
    legacy.add_argument(
        "--calibration-source",
        default=(
            "Ti5 hardware.conf soft limits union observed 2026-08 teleop envelope (A17)"
        ),
        help="calibration envelope provenance note",
    )
    legacy.add_argument("--license", default="owner-authorized")
    legacy.add_argument("--consent", default="not-recorded")
    legacy.add_argument("--created-at", default=None)
    legacy.set_defaults(func=_cmd_import_legacy_dualarm)

    convert = subparsers.add_parser("convert", help="export a native dataset to LeRobot v3")
    convert.add_argument("dataset")
    convert.add_argument("--to", choices=["lerobot"], default="lerobot")
    convert.add_argument("--out", required=True)
    convert.add_argument("--mode", choices=["images", "videos"], default="images")
    convert.add_argument("--fps", type=int, default=None)
    convert.add_argument("--sample-policy", choices=["strict", "hold"], default="strict")
    convert.add_argument("--no-images", action="store_true")
    selection = convert.add_mutually_exclusive_group()
    selection.add_argument(
        "--episodes",
        default=None,
        help="comma-separated episode ids to export; default is every episode",
    )
    selection.add_argument(
        "--qc-selection", type=Path, help="export episodes from an approved QC decision",
    )
    convert.set_defaults(func=_cmd_convert)

    qc = subparsers.add_parser("qc", help="plan and decide offline dataset batch reviews")
    qc_sub = qc.add_subparsers(dest="qc_command", required=True)
    plan = qc_sub.add_parser("plan", help="validate a dataset and freeze an episode sample")
    plan.add_argument("dataset")
    plan.add_argument("--sample-size", type=int, required=True)
    plan.add_argument("--max-failure-percent", type=int, required=True)
    plan.add_argument("--out", type=Path, required=True)
    plan.set_defaults(func=_cmd_qc_plan)

    decide = qc_sub.add_parser("decide", help="apply operator reviews to a QC plan")
    decide.add_argument("dataset")
    decide.add_argument("--plan", type=Path, required=True)
    decide.add_argument("--reviews", type=Path, required=True)
    decide.add_argument("--out", type=Path, required=True)
    decide.set_defaults(func=_cmd_qc_decide)

    bridge = qc_sub.add_parser(
        "bridge", help="convert a Studio review snapshot into QC review receipts",
    )
    bridge.add_argument("--snapshot", type=Path, required=True)
    bridge.add_argument("--plan", type=Path, required=True)
    bridge.add_argument("--mapping", type=Path, required=True)
    bridge.add_argument("--out", type=Path, required=True)
    bridge.add_argument("--report", type=Path, required=True)
    bridge.set_defaults(func=_cmd_qc_bridge)

    annot = subparsers.add_parser(
        "annot", help="JCR-MMR-002 bottle annotation / QA / audit (optional annot extra)"
    )
    annot_sub = annot.add_subparsers(dest="annot_command", required=True)

    annotate = annot_sub.add_parser(
        "annotate", help="label one camera with the two-stage detector"
    )
    annotate.add_argument("--config", default=None)
    annotate.add_argument(
        "--camera", required=True, choices=["front", "wrist_left", "wrist_right"]
    )
    annotate.add_argument("--only-episodes", default=None, help="comma-separated episode ids")
    annotate.add_argument("--limit-model-frames", type=int, default=0)
    annotate.set_defaults(func=_cmd_annot_annotate)

    assemble = annot_sub.add_parser(
        "assemble", help="join the JSONL annotations into detections.parquet"
    )
    assemble.add_argument("--config", default=None)
    assemble.set_defaults(func=_cmd_annot_assemble)

    qa = annot_sub.add_parser("qa", help="per-episode inventory / lift / wrist QA")
    qa.add_argument("--config", default=None)
    qa.add_argument("--only-episodes", default=None)
    qa.set_defaults(func=_cmd_annot_qa)

    audit = annot_sub.add_parser("audit", help="read-only audit of the annotation run")
    audit.add_argument("--config", default=None)
    audit.add_argument("--dataset-root", default=None)
    audit.add_argument("--annot-dir", default=None)
    audit.add_argument("--brands", default=None, help="comma list; default from the annotation")
    audit.add_argument("--fps", type=float, default=None)
    audit.add_argument("--image-size", type=int, nargs=2, default=None, metavar=("W", "H"))
    audit.add_argument("--top-strip-y1", type=int, default=None)
    audit.add_argument("--shelf-band", type=int, nargs=2, default=None)
    audit.add_argument("--start-window", type=float, nargs=2, default=None)
    audit.add_argument("--end-window", type=float, nargs=2, default=None)
    audit.add_argument("--min-support", type=int, default=None)
    audit.add_argument("--close-hi", type=float, default=None)
    audit.add_argument("--close-lo", type=float, default=None)
    audit.add_argument("--close-hold", type=int, default=None)
    audit.add_argument("--verify-videos", action="store_true")
    audit.add_argument("--json", default=None)
    audit.add_argument("--no-report", action="store_true")
    audit.set_defaults(func=_cmd_annot_audit)

    report = subparsers.add_parser("report", help="render a quality report")
    report.add_argument("report")
    report.add_argument("--format", choices=["md", "json"], default="md")
    report.set_defaults(func=_cmd_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "profile":
            if args.action == "show" and not args.profile_id:
                raise UsageError("profile show requires a profile id")
            return args.func(args)
        return args.func(args)
    except JchengError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
