"""Unit tests for FaceWatch video FrameSource."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from config import load_settings
from frame_source import FrameSource


def _create_sample_video(
    path: Path,
    *,
    num_frames: int = 5,
    width: int = 320,
    height: int = 240,
) -> Path:
    """Create a short synthetic AVI video file for testing."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened(), "Failed to open VideoWriter for sample video"
    try:
        for idx in range(num_frames):
            frame = np.full(
                (height, width, 3), fill_value=(idx * 40) % 255, dtype=np.uint8
            )
            writer.write(frame)
    finally:
        writer.release()
    return path


class _FakeCapture:
    """Deterministic VideoCapture test double for stream drop simulation."""

    def __init__(
        self,
        behaviors: list[tuple[bool, np.ndarray | None]],
        opened: bool = True,
    ) -> None:
        self._behaviors = list(behaviors)
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self._opened and not self.released

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self.isOpened() or not self._behaviors:
            return False, None
        return self._behaviors.pop(0)

    def release(self) -> None:
        self.released = True

    def set(self, prop_id: int, value: float) -> bool:
        return True


def test_frame_source_reads_and_resizes_sample_video(tmp_path: Path) -> None:
    video_path = _create_sample_video(
        tmp_path / "sample.avi", num_frames=5, width=320, height=240
    )

    with FrameSource(video_path, frame_width=160) as source:
        assert not source.is_live
        frames: list[np.ndarray] = []
        while True:
            ok, frame = source.read()
            if not ok:
                assert isinstance(frame, np.ndarray)
                assert frame.size == 0
                break
            frames.append(frame)

    assert len(frames) == 5
    assert all(frame.shape == (120, 160, 3) for frame in frames)


def test_frame_source_preserves_native_size_when_width_zero(
    tmp_path: Path,
) -> None:
    video_path = _create_sample_video(
        tmp_path / "native.avi", num_frames=2, width=320, height=240
    )

    source = FrameSource(video_path, frame_width=0)
    ok, frame = source.read()
    source.release()

    assert ok is True
    assert frame.shape == (240, 320, 3)

    ok_after_release, empty = source.read()
    assert ok_after_release is False
    assert empty.size == 0


def test_frame_source_switches_via_env_config(tmp_path: Path) -> None:
    video_a = _create_sample_video(
        tmp_path / "cam_a.avi", num_frames=2, width=320, height=240
    )
    video_b = _create_sample_video(
        tmp_path / "cam_b.avi", num_frames=3, width=400, height=200
    )

    env_a = tmp_path / "a.env"
    env_a.write_text(
        f"CAMERA_SOURCE={video_a}\nFRAME_WIDTH=160\n", encoding="utf-8"
    )
    env_b = tmp_path / "b.env"
    env_b.write_text(
        f"CAMERA_SOURCE={video_b}\nFRAME_WIDTH=200\n", encoding="utf-8"
    )

    cfg_a = load_settings(env_a, strict=False, include_os_env=False)
    cfg_b = load_settings(env_b, strict=False, include_os_env=False)

    with FrameSource(
        cfg_a.parsed_camera_source, frame_width=cfg_a.frame_width
    ) as src_a:
        ok, frame_a = src_a.read()
        assert ok and frame_a.shape == (120, 160, 3)

    with FrameSource(
        cfg_b.parsed_camera_source, frame_width=cfg_b.frame_width
    ) as src_b:
        ok, frame_b = src_b.read()
        assert ok and frame_b.shape == (100, 200, 3)


def test_frame_source_reconnects_with_exponential_backoff_and_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sample_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    captures: list[_FakeCapture] = [
        # Initial capture: 1 good frame, then drops.
        _FakeCapture([(True, sample_frame), (False, None)]),
        # Attempt 1: fails to open.
        _FakeCapture([], opened=False),
        # Attempt 2: opens, but read fails.
        _FakeCapture([(False, None)], opened=True),
        # Attempt 3: recovers cleanly.
        _FakeCapture(
            [(True, sample_frame), (True, sample_frame)], opened=True
        ),
    ]
    recorded_sleeps: list[float] = []

    def fake_factory(_: Any) -> _FakeCapture:
        return captures.pop(0)

    with caplog.at_level(logging.INFO, logger="facewatch.frame_source"):
        source = FrameSource(
            "rtsp://camera.local/stream",
            frame_width=160,
            initial_backoff=0.5,
            max_backoff=4.0,
            max_retries=5,
            capture_factory=fake_factory,
            sleep_fn=recorded_sleeps.append,
        )
        assert source.is_live

        ok1, frame1 = source.read()
        ok2, frame2 = source.read()
        source.release()

    assert ok1 is True and frame1.shape == (120, 160, 3)
    assert ok2 is True and frame2.shape == (120, 160, 3)
    assert recorded_sleeps == [0.5, 1.0, 2.0]
    assert "reconnecting in 0.50s" in caplog.text
    assert "reconnecting in 1.00s" in caplog.text
    assert "reconnecting in 2.00s" in caplog.text
    assert "Reconnected to video source" in caplog.text


def test_frame_source_returns_false_after_max_retries(
    caplog: pytest.LogCaptureFixture,
) -> None:
    recorded_sleeps: list[float] = []

    def dead_factory(_: Any) -> _FakeCapture:
        return _FakeCapture([], opened=False)

    with caplog.at_level(logging.WARNING, logger="facewatch.frame_source"):
        source = FrameSource(
            "http://192.168.1.50:8080/video",
            initial_backoff=0.25,
            max_backoff=0.5,
            max_retries=3,
            capture_factory=dead_factory,
            sleep_fn=recorded_sleeps.append,
        )
        ok, frame = source.read()
        source.release()

    assert ok is False
    assert isinstance(frame, np.ndarray)
    assert frame.size == 0
    assert recorded_sleeps == [0.25, 0.5, 0.5]
    assert "Failed to read from video source" in caplog.text


def test_frame_source_invalid_inputs_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        FrameSource("")

    with pytest.raises(ValueError, match="Camera index"):
        FrameSource(-1)

    with pytest.raises(FileNotFoundError, match="not found"):
        FrameSource(tmp_path / "nonexistent.mp4")
