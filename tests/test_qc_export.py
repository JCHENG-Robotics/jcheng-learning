import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from jcheng_learning.errors import DatasetError
from jcheng_learning.lerobot import export
from jcheng_learning.native import reader
from jcheng_learning.synthetic import generate


@pytest.fixture
def dataset(tmp_path):
    root, digest = generate(
        root=tmp_path,
        profile_id="armpi_ultra",
        episodes=3,
        frames=4,
        fps=10,
        seed=2026,
        image_size=(16, 12),
    )
    return root, "sha256:" + digest


def test_native_reader_only_loads_requested_episode_frames(dataset, monkeypatch):
    root, _ = dataset
    read_ids = []
    read_jsonl = reader.read_jsonl

    def record_reads(path):
        read_ids.append(path.parent.name)
        return read_jsonl(path)

    monkeypatch.setattr(reader, "read_jsonl", record_reads)
    selected_ids = ("ep_0002", "ep_0000")
    episodes = reader.NativeDatasetReader(root).episodes(episode_ids=selected_ids)
    assert tuple(episode.episode_id for episode in episodes) == selected_ids
    assert tuple(read_ids) == selected_ids


@pytest.mark.parametrize(
    ("episode_ids", "message"),
    [
        ((), "selection is empty"),
        (("ep_0000", "ep_0000"), "contains duplicates"),
        (("ep_0000", "ep_9999"), "unknown episodes"),
    ],
)
def test_native_reader_rejects_invalid_selection_before_reading(dataset, episode_ids, message):
    root, _ = dataset
    episodes = reader.NativeDatasetReader(root).episodes(episode_ids=episode_ids)
    with pytest.raises(DatasetError, match=message):
        next(episodes)


class RecordingWriter:
    def __init__(self, root):
        self.root = root
        self.frames = 0
        self.episodes = 0

    @classmethod
    def create(cls, *, root, **kwargs):
        return cls(root)

    def add_frame(self, row):
        self.frames += 1

    def save_episode(self):
        self.episodes += 1

    def finalize(self):
        meta = self.root / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text(
            json.dumps({"total_frames": self.frames, "total_episodes": self.episodes}),
            encoding="utf-8",
        )


def test_qc_export_uses_selection_and_one_validation_report(tmp_path, dataset, monkeypatch):
    from jcheng_learning import qc

    root, digest = dataset
    selection = tmp_path / "selection.json"
    destination = tmp_path / "export"
    selected_ids = ("ep_0002", "ep_0000")
    selection_digest = "sha256:" + "a" * 64
    reports = []
    validated_sources = []
    validate_dataset = qc.validate_dataset

    def record_validation(source):
        validated_sources.append(source)
        return validate_dataset(source)

    def load_selection(path, *, dataset_id, root_sha256, report):
        assert path == selection
        assert dataset_id == root.name
        assert root_sha256 == digest
        assert report["dataset"]["root_sha256"] == digest
        assert report["summary"]["usable_for_training"] is True
        reports.append(report)
        return SimpleNamespace(episode_ids=selected_ids, sha256=selection_digest)

    monkeypatch.setattr(export, "_lerobot", lambda: RecordingWriter)
    monkeypatch.setattr(qc, "load_qc_selection", load_selection)
    monkeypatch.setattr(qc, "validate_dataset", record_validation)
    result = export.export_native_dataset(
        root, destination, include_images=False, qc_selection=selection
    )

    assert result.episode_ids == selected_ids
    assert result.frames == 8
    assert validated_sources == [root]
    metadata = json.loads((destination / "jcheng" / "export.json").read_text())
    assert metadata["qc_selection_sha256"] == selection_digest
    assert metadata["source"]["root_sha256"] == digest
    assert metadata["episodes"] == list(selected_ids)
    assert metadata["source_validated"] is True
    assert [json.loads((destination / "jcheng" / "quality.json").read_text())] == reports


def test_qc_export_rejects_path_inside_source(tmp_path, dataset):
    root, _ = dataset
    alias = tmp_path / "dataset-alias"
    alias.symlink_to(root, target_is_directory=True)
    destination = alias / "new-export"
    with pytest.raises(DatasetError, match="outside the source dataset"):
        export.export_native_dataset(root, destination, qc_selection=tmp_path / "selection.json")
    assert not destination.exists()


@pytest.mark.parametrize("name", ["dataset.yaml", "provenance.json", "SHA256SUMS"])
def test_qc_export_rejects_linked_source_metadata(tmp_path, dataset, name):
    root, _ = dataset
    metadata = root / name
    original = tmp_path / name
    metadata.rename(original)
    metadata.symlink_to(original)
    destination = tmp_path / "export"
    with pytest.raises(DatasetError, match="dataset member path contains a symlink"):
        export.export_native_dataset(root, destination, qc_selection=tmp_path / "selection.json")
    assert not destination.exists()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"episodes": ["ep_0000"]}, "cannot be combined"),
        ({"verify": False}, "requires source integrity and quality validation"),
        ({"validate_source": False}, "requires source integrity and quality validation"),
    ],
)
def test_qc_export_requires_both_validators(tmp_path, dataset, kwargs, message):
    root, _ = dataset
    destination = tmp_path / "export"
    with pytest.raises(DatasetError, match=message):
        export.export_native_dataset(
            root, destination, qc_selection=tmp_path / "selection.json", **kwargs
        )
    assert not destination.exists()


def test_qc_export_discards_results_when_source_root_changes(tmp_path, dataset, monkeypatch):
    from jcheng_learning import qc

    root, _ = dataset
    destination = tmp_path / "export"

    class SourceChangingWriter(RecordingWriter):
        def finalize(self):
            super().finalize()
            with (root / "SHA256SUMS").open("a", encoding="utf-8") as handle:
                handle.write("\n")

    def load_selection(path, *, dataset_id, root_sha256, report):
        return SimpleNamespace(episode_ids=("ep_0000",), sha256="sha256:" + "a" * 64)

    monkeypatch.setattr(export, "_lerobot", lambda: SourceChangingWriter)
    monkeypatch.setattr(qc, "load_qc_selection", load_selection)
    with pytest.raises(DatasetError, match="root hash changed during export"):
        export.export_native_dataset(
            root, destination, include_images=False, qc_selection=tmp_path / "selection.json"
        )
    assert not destination.exists()
    assert not list(tmp_path.glob(".export.*"))


def test_qc_export_preserves_concurrent_output(tmp_path, dataset, monkeypatch):
    from jcheng_learning import qc

    root, _ = dataset
    destination = tmp_path / "export"
    rename = Path.rename

    def publish_concurrent_output(source, target):
        if target == destination:
            destination.mkdir()
            (destination / "other-export").touch()
        return rename(source, target)

    def load_selection(path, *, dataset_id, root_sha256, report):
        return SimpleNamespace(episode_ids=("ep_0000",), sha256="sha256:" + "a" * 64)

    monkeypatch.setattr(export, "_lerobot", lambda: RecordingWriter)
    monkeypatch.setattr(qc, "load_qc_selection", load_selection)
    monkeypatch.setattr(Path, "rename", publish_concurrent_output)
    with pytest.raises(DatasetError, match="could not publish QC export"):
        export.export_native_dataset(
            root, destination, include_images=False, qc_selection=tmp_path / "selection.json"
        )
    assert list(destination.iterdir()) == [destination / "other-export"]
    assert not list(tmp_path.glob(".export.*"))


def test_export_writes_source_row_to_output_frame_map(tmp_path, dataset, monkeypatch):
    root, _ = dataset
    destination = tmp_path / "export"
    monkeypatch.setattr(export, "_lerobot", lambda: RecordingWriter)
    result = export.export_native_dataset(
        root, destination, include_images=False, validate_source=False
    )
    mapping = destination / "jcheng" / "episode-map.jsonl"
    rows = [json.loads(line) for line in mapping.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == result.frames == 12
    assert {(row["output_episode_index"], row["output_frame_index"]) for row in rows} == {
        (episode, frame) for episode in range(3) for frame in range(4)
    }
    assert [row["episode_id"] for row in rows] == [
        episode for episode in ("ep_0000", "ep_0001", "ep_0002") for _ in range(4)
    ]
    for row in rows:
        assert row["native_frame_index"] == row["output_frame_index"]
        assert row["source_map"] is None and row["source_index"] is None
        assert isinstance(row["t_ns"], int)
    metadata = json.loads((destination / "jcheng" / "export.json").read_text(encoding="utf-8"))
    assert metadata["episode_map"] == "jcheng/episode-map.jsonl"
    assert metadata["episode_map_rows"] == len(rows)
    assert metadata["episode_map_sha256"] == "sha256:" + hashlib.sha256(mapping.read_bytes()).hexdigest()
    assert metadata["independent_measurement"] is None
    assert metadata["training_admission"] == "unknown"
    assert metadata["qc_admission"] == "unknown"


def test_export_frame_map_joins_source_sidecar_for_dropped_frames(tmp_path, dataset, monkeypatch):
    from jcheng_learning.io.hashing import write_sha256sums
    from jcheng_learning.io.jsonl import read_jsonl, write_jsonl

    root, _ = dataset
    for ep_index, ep_id in enumerate(("ep_0000", "ep_0001", "ep_0002")):
        sidecar_rows = [
            {
                "frame_index": index,
                "source_episode_index": 900 + ep_index,
                "source_frame_index": ep_index * 10 + index,
                "source_index": 1000 + ep_index * 100 + index,
            }
            for index in range(4)
        ]
        write_jsonl(root / "episodes" / ep_id / "source_frames.jsonl", sidecar_rows)
    frames_path = root / "episodes" / "ep_0000" / "frames.jsonl"
    frames = [frame for _, frame in read_jsonl(frames_path)]
    frames[1]["valid"] = False
    write_jsonl(frames_path, frames)
    write_sha256sums(root)

    destination = tmp_path / "export"
    monkeypatch.setattr(export, "_lerobot", lambda: RecordingWriter)
    result = export.export_native_dataset(
        root, destination, include_images=False, validate_source=False
    )
    assert (result.frames, result.dropped_frames) == (11, 1)
    rows = [json.loads(line) for line in
            (destination / "jcheng" / "episode-map.jsonl").read_text(encoding="utf-8").splitlines()]
    first = [row for row in rows if row["episode_id"] == "ep_0000"]
    assert [row["native_frame_index"] for row in first] == [0, 2, 3]
    assert [row["output_frame_index"] for row in first] == [0, 1, 2]
    assert [row["source_index"] for row in first] == [1000, 1002, 1003]
    assert [row["source_frame_index"] for row in first] == [0, 2, 3]
    assert all(row["source_map"] == "episodes/ep_0000/source_frames.jsonl" for row in first)
    second = [row for row in rows if row["episode_id"] == "ep_0001"]
    assert [row["source_index"] for row in second] == [1100, 1101, 1102, 1103]
