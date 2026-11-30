import numpy as np
import pytest

from jcheng_learning.errors import DatasetError, UsageError
from jcheng_learning.evaluate import (
    SAMPLE_MODES,
    _select_indices,
    evaluate_checkpoint,
    frame_error_stats,
    main,
    parse_args,
)
from jcheng_learning.rollout import (
    _curve_stats,
    _normalize_modes,
    _window_means,
    rollout_checkpoint,
)


def test_legacy_flat_cli_still_routes_to_teacher():
    parsed = parse_args(["--checkpoint", "c", "--dataset", "d", "--out", "o"])
    assert parsed.command == "teacher"
    assert parsed.split == "held_out"
    assert parsed.sample_mode == "sequential"


def test_rollout_subcommand_parses():
    parsed = parse_args(
        [
            "rollout",
            "--checkpoint",
            "c",
            "--dataset",
            "d",
            "--out",
            "o",
            "--modes",
            "feedback",
            "--max-steps",
            "12",
        ]
    )
    assert parsed.command == "rollout"
    assert parsed.modes == "feedback"
    assert parsed.max_steps == 12


def test_empty_cli_prints_help_and_fails(capsys):
    assert main([]) == 2
    assert "teacher" in capsys.readouterr().out


def test_version_exits_zero():
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0


def test_bad_split_and_samples_rejected_before_torch(tmp_path):
    with pytest.raises(UsageError):
        evaluate_checkpoint(
            checkpoint=tmp_path / "ckpt",
            val_root=tmp_path / "data",
            out=tmp_path / "out.json",
            samples=0,
        )
    with pytest.raises(UsageError):
        evaluate_checkpoint(
            checkpoint=tmp_path / "ckpt",
            val_root=tmp_path / "data",
            out=tmp_path / "out.json",
            split="dev",
        )


def test_unknown_rollout_mode_rejected_before_torch(tmp_path):
    with pytest.raises(UsageError):
        rollout_checkpoint(
            checkpoint=tmp_path / "ckpt",
            dataset_root=tmp_path / "data",
            out=tmp_path / "out.json",
            modes=("bogus",),
        )


def test_select_indices_sequential_is_historical():
    assert _select_indices(100, 10, "sequential", 0) == list(range(10))
    assert _select_indices(5, 10, "sequential", 0) == list(range(5))


def test_select_indices_uniform_is_seeded_sorted_and_unique():
    first = _select_indices(1000, 100, "uniform", 0)
    second = _select_indices(1000, 100, "uniform", 0)
    other = _select_indices(1000, 100, "uniform", 1)
    assert first == second
    assert first == sorted(first)
    assert len(set(first)) == len(first) == 100
    assert first != other
    assert set(SAMPLE_MODES) == {"sequential", "uniform"}


def test_frame_error_stats_masks_padded_steps():
    prediction = np.array([[0.0, 0.0], [0.0, 0.0], [10.0, 10.0]], dtype=np.float32)
    truth = np.zeros((3, 2), dtype=np.float32)
    stats = frame_error_stats(prediction, truth, [False, False, True])
    assert stats["steps"] == 3
    assert stats["valid_steps"] == 2
    assert stats["padded_steps"] == 1
    assert stats["action_mae"] == pytest.approx(10.0 / 3.0)
    assert stats["action_mae_valid"] == pytest.approx(0.0)
    assert stats["step_mae"] == [0.0, 0.0, 10.0]
    assert stats["valid_mask"] == [True, True, False]
    assert stats["dim_mae_valid"] == [0.0, 0.0]


def test_frame_error_stats_single_action_vector():
    stats = frame_error_stats([1.0, -1.0], [0.0, 0.0])
    assert stats["steps"] == 1
    assert stats["action_mae"] == pytest.approx(1.0)
    assert stats["action_rmse"] == pytest.approx(1.0)


def test_frame_error_stats_rejects_dimension_mismatch():
    with pytest.raises(DatasetError):
        frame_error_stats(np.zeros((2, 3)), np.zeros((2, 4)))


def test_frame_error_stats_rejects_non_finite():
    bad = np.zeros((2, 3), dtype=np.float32)
    bad[1, 1] = np.nan
    with pytest.raises(DatasetError, match="non-finite"):
        frame_error_stats(bad, np.zeros((2, 3)))


def test_curve_stats_summarizes():
    stats = _curve_stats([1.0, 2.0, 3.0, 4.0])
    assert stats["steps"] == 4
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["first_step"] == pytest.approx(1.0)
    assert stats["first_10_mean"] == pytest.approx(2.5)
    assert len(stats["windows"]) == 4


def test_window_means_are_contiguous():
    windows = _window_means(list(range(25)), buckets=10)
    assert windows[0]["start"] == 0
    assert windows[-1]["end"] == 24
    for previous, current in zip(windows, windows[1:]):
        assert current["start"] == previous["end"] + 1


def test_normalize_modes():
    assert _normalize_modes("both") == ("feedback", "chunked")
    assert _normalize_modes("chunked") == ("chunked",)
    assert _normalize_modes(("feedback", "feedback")) == ("feedback",)
    with pytest.raises(UsageError):
        _normalize_modes(())
