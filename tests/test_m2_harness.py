from pathlib import Path

import pytest

from jcheng_learning.errors import DatasetError
from jcheng_learning.evaluate import _limitations, _rename_cameras, _source_class
from jcheng_learning.train import train_rehearsal


def test_train_and_eval_modules_import_without_torch():
    import jcheng_learning.evaluate  # noqa: F401
    import jcheng_learning.train  # noqa: F401


def test_rename_cameras():
    sample = {
        "observation.images.external": 1,
        "observation.images.wrist": 2,
        "observation.state": 3,
    }
    renamed = _rename_cameras(sample, 2)
    assert renamed["observation.images.camera1"] == 1
    assert renamed["observation.images.camera2"] == 2
    assert "observation.images.external" not in renamed


def test_limitations_follow_source_class():
    synthetic = _limitations("synthetic")
    assert any("Synthetic training dataset" in item for item in synthetic)
    formal = _limitations("own-real")
    assert any("own-real" in item for item in formal)
    assert not any("Synthetic training dataset" in item for item in formal)
    assert any("unknown" in item for item in _limitations(None))


def test_source_class_reads_sidecar(tmp_path):
    assert _source_class(tmp_path) is None
    (tmp_path / "jcheng").mkdir()
    (tmp_path / "jcheng" / "provenance.json").write_text(
        '{"source_class": "own-real"}', encoding="utf-8"
    )
    assert _source_class(tmp_path) == "own-real"


def test_train_rehearsal_rejects_missing_dataset(tmp_path):
    with pytest.raises(DatasetError):
        train_rehearsal(
            train_root=tmp_path / "missing",
            out=tmp_path / "run",
            steps=1,
            batch_size=1,
        )
