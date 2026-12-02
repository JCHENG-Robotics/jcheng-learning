"""LRN-001/LRN-002: dataset member paths stay inside the dataset root."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from jcheng_learning.errors import DatasetError
from jcheng_learning.io import hashing
from jcheng_learning.io.hashing import verify_sha256sums
from jcheng_learning.native import NativeDatasetReader
from jcheng_learning.synthetic import generate


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    root, _ = generate(
        root=tmp_path,
        profile_id="armpi_ultra",
        episodes=1,
        frames=3,
        fps=10,
        seed=11,
        image_size=(16, 12),
    )
    return root


def _rewrite_first_image_path(root: Path, relative: str) -> None:
    frames_path = root / "episodes" / "ep_0000" / "frames.jsonl"
    lines = frames_path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[0])
    row["observation"]["images"]["external"]["path"] = relative
    lines[0] = json.dumps(row, sort_keys=True)
    frames_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _append_sums(root: Path, digest: str, rel: str) -> None:
    with (root / "SHA256SUMS").open("a", encoding="utf-8") as handle:
        handle.write(f"{digest}  {rel}\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _episode(root: Path):
    reader = NativeDatasetReader(root, verify=False)
    return next(iter(reader.episodes()))


def test_valid_dataset_still_reads_images(dataset: Path) -> None:
    episode = _episode(dataset)
    path = episode.image_path(0, "external")
    assert path.is_file()
    assert path.is_relative_to(dataset)
    assert verify_sha256sums(dataset) == []


@pytest.mark.parametrize(
    "relative",
    [
        "../../outside.png",
        "images/../../outside.png",
        "/etc/passwd",
    ],
)
def test_image_member_traversal_and_absolute_paths_are_rejected(
    dataset: Path, relative: str
) -> None:
    _rewrite_first_image_path(dataset, relative)
    episode = _episode(dataset)
    with pytest.raises(DatasetError):
        episode.image_path(0, "external")


def test_image_member_symlink_escape_is_rejected(dataset: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"outside-secret")
    link = dataset / "episodes" / "ep_0000" / "images" / "external" / "escape.png"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)
    _rewrite_first_image_path(dataset, "images/external/escape.png")

    episode = _episode(dataset)
    with pytest.raises(DatasetError, match="symlink"):
        episode.image_path(0, "external")
    with pytest.raises(DatasetError, match="symlink"):
        episode.image(0, "external")


def test_episode_id_traversal_is_rejected_before_reading(dataset: Path) -> None:
    outside = dataset.parent / "outside"
    outside.mkdir()
    (outside / "meta.json").write_text(
        json.dumps({"schema": "jcheng.episode.v1", "frames": 3}),
        encoding="utf-8",
    )
    (outside / "frames.jsonl").write_text(
        "\n".join(
            json.dumps({"frame_index": index, "t_ns": index})
            for index in range(3)
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = dataset / "dataset.yaml"
    text = manifest.read_text(encoding="utf-8")
    manifest.write_text(
        text.replace("- id: ep_0000", "- id: ../../outside"),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError):
        list(NativeDatasetReader(dataset, verify=False).episodes())


def test_sha256sums_absolute_member_is_rejected_without_hashing(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside-secret")
    _append_sums(dataset, _sha256(outside), str(outside))

    calls: list[Path] = []
    original = hashing.file_sha256

    def spy(path: Path) -> str:
        calls.append(Path(path))
        return original(path)

    monkeypatch.setattr(hashing, "file_sha256", spy)
    with pytest.raises(DatasetError):
        verify_sha256sums(dataset)
    assert calls == []


def test_sha256sums_relative_traversal_is_rejected_without_hashing(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside-secret")
    _append_sums(dataset, _sha256(outside), "../../outside.bin")

    calls: list[Path] = []
    original = hashing.file_sha256

    def spy(path: Path) -> str:
        calls.append(Path(path))
        return original(path)

    monkeypatch.setattr(hashing, "file_sha256", spy)
    with pytest.raises(DatasetError):
        verify_sha256sums(dataset)
    assert calls == []


def test_sha256sums_symlink_member_is_reported_without_reading_target(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside-secret")
    link = dataset / "link.bin"
    link.symlink_to(outside)
    _append_sums(dataset, _sha256(outside), "link.bin")

    calls: list[Path] = []
    original = hashing.file_sha256

    def spy(path: Path) -> str:
        calls.append(Path(path))
        return original(path)

    monkeypatch.setattr(hashing, "file_sha256", spy)
    problems = verify_sha256sums(dataset)
    assert any("invalid dataset member" in problem for problem in problems)
    assert outside not in calls
    assert all("outside-secret" not in problem for problem in problems)


def test_error_text_does_not_reveal_external_content(dataset: Path) -> None:
    _rewrite_first_image_path(dataset, "../outside-secret-name.png")
    episode = _episode(dataset)
    with pytest.raises(DatasetError) as excinfo:
        episode.image(0, "external")
    assert "outside-secret" not in str(excinfo.value)


def test_duplicate_or_unnormalized_members_are_rejected(dataset: Path) -> None:
    digest = "0" * 64
    for rel in ("a//b", "./a", "a/./b", "a/"):
        with pytest.raises(DatasetError):
            # read_sha256sums is the parser shared by the integrity path.
            (dataset / "SHA256SUMS").write_text(
                f"{digest}  {rel}\n", encoding="utf-8"
            )
            verify_sha256sums(dataset)
