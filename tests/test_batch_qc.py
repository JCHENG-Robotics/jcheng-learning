import hashlib
import json
from pathlib import Path

import pytest

from jcheng_learning.cli import main
from jcheng_learning.lerobot import export
from jcheng_learning.synthetic import generate


def _dataset(parent, *, created_at="2026-01-01T00:00:00+00:00"):
    root, _ = generate(
        root=parent,
        profile_id="gate2_arm",
        episodes=4,
        frames=4,
        fps=5,
        seed=23,
        created_at=created_at,
    )
    return root


@pytest.fixture
def dataset(tmp_path):
    return _dataset(tmp_path / "dataset")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, payload):
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def _sha256(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _plan_command(dataset, path, *, sample_size=2, threshold=50):
    return main([
        "qc", "plan", str(dataset), "--sample-size", str(sample_size),
        "--max-failure-percent", str(threshold), "--out", str(path),
    ])


def _plan(dataset, path, *, threshold=50):
    assert _plan_command(dataset, path, threshold=threshold) == 0
    return _read(path)


def _review(sample, verdict="pass"):
    return {
        "episode_id": sample["episode_id"],
        "verdict": verdict,
        "reviewer": "local-reviewer",
    }


def _reviews(path, plan_path, rows):
    _write(path, {
        "schema": "jcheng.dataset-qc-reviews.v1",
        "plan_sha256": _sha256(plan_path),
        "reviews": rows,
    })
    return path


def _decide(dataset, plan_path, reviews, decision):
    return main([
        "qc", "decide", str(dataset), "--plan", str(plan_path),
        "--reviews", str(reviews), "--out", str(decision),
    ])


def _convert(dataset, decision, output):
    return main([
        "convert", str(dataset), "--qc-selection", str(decision),
        "--out", str(output), "--no-images",
    ])


def test_plan_samples_are_deterministic_and_content_bound(dataset, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan = _plan(dataset, plan_path)
    same_dataset = _dataset(tmp_path / "another-location")
    second_path = tmp_path / "another-plan.json"
    assert _plan(same_dataset, second_path) == plan
    assert second_path.read_bytes() == plan_path.read_bytes()
    assert plan["schema"] == "jcheng.dataset-qc-plan.v1"
    assert plan["dataset"] == {
        "id": dataset.name,
        "root_sha256": _sha256(dataset / "SHA256SUMS"),
    }
    assert plan["policy"]["sample_size"] == 2
    assert plan["policy"]["max_failure_percent"] == 50
    sample = plan["sample"]
    assert len(sample) == 2
    assert len({row["episode_id"] for row in sample}) == 2
    for row in sample:
        directory = dataset / "episodes" / row["episode_id"]
        members = sorted(path for path in directory.rglob("*") if path.is_file())
        assert members
        digest = hashlib.sha256()
        for path in members:
            digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
            digest.update(path.read_bytes())
        assert row["episode_digest"] == digest.hexdigest()


def test_plan_rejects_changed_dataset_bytes(dataset, tmp_path):
    frames = dataset / "episodes" / "ep_0000" / "frames.jsonl"
    frames.write_bytes(frames.read_bytes() + b"\n")
    output = tmp_path / "plan.json"
    assert _plan_command(dataset, output) != 0
    assert not output.exists()


def test_plan_rejects_linked_episode_frames_without_opening_target(dataset, tmp_path, monkeypatch):
    frames = dataset / "episodes" / "ep_0000" / "frames.jsonl"
    outside = frames.rename(tmp_path / "frames-outside-dataset.jsonl")
    frames.symlink_to(outside)
    original_open = Path.open

    def check_open(path, *args, **kwargs):
        assert path.resolve() != outside
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", check_open)
    output = tmp_path / "plan.json"
    assert _plan_command(dataset, output) == 1
    assert not output.exists()


def test_plan_rejects_output_inside_dataset_and_preserves_existing_output(dataset, tmp_path):
    inside = dataset / "plan.json"
    assert _plan_command(dataset, inside) == 1
    assert not inside.exists()

    existing = tmp_path / "existing.json"
    existing.write_text("existing contents", encoding="utf-8")
    assert _plan_command(dataset, existing) == 1
    assert existing.read_text(encoding="utf-8") == "existing contents"


@pytest.mark.parametrize(
    ("threshold", "verdicts", "exit_code", "status", "approved_count"),
    [
        (50, ["pass"], 4, "pending_reviews", 0),
        (49, ["pass", "fail"], 1, "rejected", 0),
        (50, ["pass", "fail"], 0, "approved", 1),
        (100, ["fail", "fail"], 1, "rejected", 0),
    ],
)
def test_decision_requires_complete_reviews_and_uses_strict_reject_threshold(
    dataset, tmp_path, threshold, verdicts, exit_code, status, approved_count,
):
    plan_path = tmp_path / "plan.json"
    plan = _plan(dataset, plan_path, threshold=threshold)
    rows = [_review(sample, verdict) for sample, verdict in zip(plan["sample"], verdicts)]
    reviews = _reviews(tmp_path / "reviews.json", plan_path, rows)
    decision = tmp_path / "decision.json"

    assert _decide(dataset, plan_path, reviews, decision) == exit_code
    result = _read(decision)
    assert result["status"] == status
    assert result["episode_ids"] == [row["episode_id"] for row in rows[:approved_count]]

    if status != "approved":
        output = tmp_path / "export"
        assert _convert(dataset, decision, output) == 1
        assert not output.exists()


@pytest.mark.parametrize("problem", ["duplicate_review", "unsampled_review", "different_plan_bytes"])
def test_decision_rejects_review_mismatches(dataset, tmp_path, problem):
    plan_path = tmp_path / "plan.json"
    plan = _plan(dataset, plan_path)
    rows = [_review(sample) for sample in plan["sample"]]
    if problem == "duplicate_review":
        rows.append({**rows[0], "reviewer": "another-reviewer"})
    if problem == "unsampled_review":
        all_ids = {path.name for path in (dataset / "episodes").iterdir()}
        sampled_ids = {row["episode_id"] for row in rows}
        rows[0]["episode_id"] = min(all_ids - sampled_ids)
    reviews = _reviews(tmp_path / "reviews.json", plan_path, rows)
    if problem == "different_plan_bytes":
        plan_path.write_bytes(plan_path.read_bytes() + b"\n")

    decision = tmp_path / "decision.json"
    assert _decide(dataset, plan_path, reviews, decision) == 1
    assert not decision.exists()


def test_decision_rechecks_sample_against_source_even_when_reviews_match_plan(dataset, tmp_path):
    plan_path = tmp_path / "plan.json"
    plan = _plan(dataset, plan_path)
    digest = plan["sample"][0]["episode_digest"].encode()
    changed = digest[:-64] + b"0" * 64
    plan_path.write_bytes(plan_path.read_bytes().replace(digest, changed, 1))
    rows = [_review(sample) for sample in plan["sample"]]
    reviews = _reviews(tmp_path / "reviews.json", plan_path, rows)
    decision = tmp_path / "decision.json"

    assert _decide(dataset, plan_path, reviews, decision) == 1
    assert not decision.exists()


def test_review_input_order_does_not_change_decision(dataset, tmp_path):
    plan_path = tmp_path / "plan.json"
    sample = _plan(dataset, plan_path)["sample"]
    reviews = tmp_path / "reviews.json"
    rows = [_review(sample[0]), _review(sample[1])]
    first_decision = tmp_path / "first-decision.json"
    second_decision = tmp_path / "second-decision.json"

    _reviews(reviews, plan_path, rows)
    assert _decide(dataset, plan_path, reviews, first_decision) == 0
    _reviews(reviews, plan_path, list(reversed(rows)))
    assert _decide(dataset, plan_path, reviews, second_decision) == 0
    assert first_decision.read_bytes() == second_decision.read_bytes()


class FakeLeRobotDataset:
    def __init__(self, root: Path):
        self.root = root
        self.total_frames = 0
        self.total_episodes = 0

    @classmethod
    def create(cls, *, root, **_):
        return cls(root)

    def add_frame(self, row):
        assert "action" in row
        self.total_frames += 1

    def save_episode(self):
        self.total_episodes += 1

    def finalize(self):
        meta = self.root / "meta"
        meta.mkdir(parents=True)
        _write(meta / "info.json", {
            "total_frames": self.total_frames,
            "total_episodes": self.total_episodes,
            "codebase_version": "v3.0",
        })


def test_approved_selection_exports_only_review_passes(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(export, "_lerobot", lambda: FakeLeRobotDataset)
    plan_path = tmp_path / "plan.json"
    sample = _plan(dataset, plan_path)["sample"]
    reviews = _reviews(
        tmp_path / "reviews.json", plan_path, [_review(sample[0]), _review(sample[1], "fail")],
    )
    decision = tmp_path / "decision.json"
    assert _decide(dataset, plan_path, reviews, decision) == 0

    output = tmp_path / "export"
    assert _convert(dataset, decision, output) == 0
    export_record = _read(output / "jcheng" / "export.json")
    assert export_record["episodes"] == [sample[0]["episode_id"]]
    assert export_record["qc_selection_sha256"] == _sha256(decision)
    assert _read(output / "meta" / "info.json")["total_episodes"] == 1

    payload = _read(decision)
    payload["episode_ids"] = [sample[1]["episode_id"]]
    _write(decision, payload)
    invalid_output = tmp_path / "tampered-export"
    assert _convert(dataset, decision, invalid_output) == 1
    assert not invalid_output.exists()


def test_decision_and_export_reject_another_content_root_with_same_id(dataset, tmp_path, monkeypatch):
    monkeypatch.setattr(export, "_lerobot", lambda: FakeLeRobotDataset)
    same_id = _dataset(tmp_path / "different-root", created_at="2026-01-02T00:00:00+00:00")
    assert same_id.name == dataset.name
    assert _sha256(same_id / "SHA256SUMS") != _sha256(dataset / "SHA256SUMS")
    plan_path = tmp_path / "plan.json"
    sample = _plan(dataset, plan_path)["sample"]
    reviews = _reviews(tmp_path / "reviews.json", plan_path, [_review(item) for item in sample])
    decision = tmp_path / "decision.json"

    assert _decide(same_id, plan_path, reviews, decision) == 1
    assert not decision.exists()
    assert _decide(dataset, plan_path, reviews, decision) == 0

    output = tmp_path / "export"
    assert _convert(same_id, decision, output) == 1
    assert not output.exists()
