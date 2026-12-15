"""Lossless row mapping for own-real and legacy LeRobot video imports."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import DatasetError, DependencyError
from .v3_reader import ForeignFrame


def episode_video_rows(source: Path) -> dict[int, dict[str, Any]]:
    files = sorted((source / "meta" / "episodes").rglob("*.parquet"))
    if not files:
        raise DatasetError(f"{source}: no meta/episodes/*.parquet")
    table = pa.concat_tables([pq.read_table(path) for path in files])
    rows = table.to_pylist()
    indexed = {int(row["episode_index"]): row for row in rows}
    if len(indexed) != len(rows):
        raise DatasetError("duplicate source episode index")
    return indexed


class _VideoFrameReader:
    """Decode frames on demand from one LeRobot v3 video stream."""

    def __init__(self, path: Path) -> None:
        try:
            import av
        except ImportError as exc:  # pragma: no cover - dependency boundary
            raise DependencyError(
                "video decoding needs the optional [video] extra (av)"
            ) from exc
        self._av = av
        self.path = path
        self._container = None
        self._stream = None
        self._current = None
        self._current_t = -1.0
        self._target = -1.0
        self._frames: Any = None

    def _open(self) -> None:
        self._container = self._av.open(str(self.path))
        self._stream = self._container.streams.video[0]
        # PyAV otherwise allocates up to one thread per CPU for every file.
        self._stream.thread_count = 2
        self._frames = self._container.decode(self._stream)

    def frame_at(self, t_s: float, fps: int) -> tuple[np.ndarray, int, list[int]]:
        if not math.isfinite(t_s) or t_s < 0 or t_s <= self._target:
            raise DatasetError(f"{self.path}: invalid or overlapping video time {t_s}")
        self._target = t_s
        if self._container is None:
            self._open()
        assert self._frames is not None and self._stream is not None
        while self._current is None or self._current_t < t_s - 0.5 / fps:
            try:
                frame = next(self._frames)
            except StopIteration as exc:
                raise DatasetError(
                    f"{self.path}: video ended before {t_s:.3f}s"
                ) from exc
            if frame.pts is None or not frame.time_base:
                raise DatasetError(f"{self.path}: missing video PTS or time base")
            stamp = float(frame.pts * frame.time_base)
            if self._current is not None and stamp <= self._current_t:
                raise DatasetError(f"{self.path}: non-increasing video PTS")
            self._current = frame
            self._current_t = stamp
        if abs(self._current_t - t_s) >= 0.5 / fps:
            raise DatasetError(f"{self.path}: no matching video PTS at {t_s:.6f}s")
        base = self._current.time_base
        return (self._current.to_ndarray(format="rgb24"), self._current.pts,
                [base.numerator, base.denominator])

    def close(self) -> None:
        if self._container is not None:
            self._container.close()
            self._container = None
            self._stream = None
            self._frames = None
            self._current = None
            self._current_t = -1.0


def _video_path(
    source: Path, feature_key: str, chunk_index: int, file_index: int
) -> Path:
    return (
        source
        / "videos"
        / feature_key
        / f"chunk-{chunk_index:03d}"
        / f"file-{file_index:03d}.mp4"
    )


def mapping_params(dedup_images: bool) -> dict[str, Any]:
    return {
        "mapping": "source_frames.jsonl",
        "row_policy": "preserve",
        "dedup_images": False,
        "legacy_dedup_requested": dedup_images,
        "duplicate_rule": "RGB equality with previous row per camera within episode",
        "physical_capture_clock": "unknown",
        "source_clock": "LeRobot timestamp (seconds)",
        "video_clock": "file PTS times rational time_base (seconds)",
        "derived_clock": "episode start_ns + round((timestamp - first selected timestamp) * 1e9)",
        "image_stamp": "derived_clock",
    }


class FrameMapper:
    """Map a selected episode in order without using pixel changes as a clock."""

    def __init__(self, source: Path, cameras: list[str], fps: int):
        self.source = source
        self.cameras = cameras
        self.fps = fps
        self.readers: dict[Path, _VideoFrameReader] = {}
        self.active: dict[str, _VideoFrameReader] = {}

    def close(self) -> None:
        for decoder in self.readers.values():
            decoder.close()

    def map_episode(
        self, frames: tuple[ForeignFrame, ...], meta: dict[str, Any], start_ns: int
    ) -> Iterator[tuple[ForeignFrame, dict[str, tuple[np.ndarray, int]], dict[str, Any]]]:
        previous: dict[str, np.ndarray] = {}
        last_ns = -1
        for index, frame in enumerate(frames):
            if not math.isfinite(frame.timestamp) or frame.timestamp < 0:
                raise DatasetError("invalid LeRobot timestamp")
            t_ns = start_ns + round((frame.timestamp - frames[0].timestamp) * 1e9)
            if t_ns <= last_ns:
                raise DatasetError("LeRobot timestamps must increase at nanosecond precision")
            last_ns = t_ns
            images = {}
            details = {}
            for camera in self.cameras:
                feature = f"observation.images.{camera}"
                prefix = f"videos/{feature}/"
                path = _video_path(self.source, feature, int(meta[prefix + "chunk_index"]),
                                   int(meta[prefix + "file_index"]))
                if path not in self.readers:
                    if not path.is_file():
                        raise DatasetError(f"missing video {path}")
                    self.readers[path] = _VideoFrameReader(path)
                decoder = self.readers[path]
                if camera in self.active and self.active[camera] is not decoder:
                    self.active[camera].close()
                self.active[camera] = decoder
                start = float(meta[prefix + "from_timestamp"])
                end = float(meta[prefix + "to_timestamp"])
                target = start + frame.timestamp
                if not math.isfinite(end) or start < 0 or target >= end:
                    raise DatasetError(f"{path}: timestamp outside episode video window")
                pixels, pts, base = decoder.frame_at(target, self.fps)
                if pts * base[0] / base[1] >= end:
                    raise DatasetError(f"{path}: video PTS outside episode window")
                details[camera] = {
                    "path": path.relative_to(self.source).as_posix(),
                    "target_s": target,
                    "pts": pts,
                    "time_base": base,
                    "duplicate": camera in previous and np.array_equal(previous[camera], pixels),
                }
                previous[camera] = pixels
                images[camera] = (pixels, t_ns)
            yield frame, images, {
                "frame_index": index,
                "t_ns": t_ns,
                "source_index": frame.index,
                "source_episode_index": frame.episode_index,
                "source_frame_index": frame.frame_index,
                "source_timestamp_s": frame.timestamp,
                "physical_capture_ns": None,
                "cameras": details,
            }
