"""Video frame acquisition with reconnection and resizing for FaceWatch."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any, Callable
from urllib.parse import urlparse

import cv2
import numpy as np

from config import settings, setup_logging

logger = logging.getLogger("facewatch.frame_source")

_LIVE_SCHEMES: frozenset[str] = frozenset(
    {"rtsp", "rtsps", "http", "https", "rtmp", "udp", "tcp"}
)


def _empty_frame() -> np.ndarray:
    """Return an empty BGR frame array matching the ndarray contract."""
    return np.empty((0, 0, 3), dtype=np.uint8)


def _parse_source(source: int | str | Path) -> tuple[int | str, bool]:
    """Normalize source and return `(capture_target, is_live_stream)`."""
    if isinstance(source, int) and not isinstance(source, bool):
        if source < 0:
            raise ValueError(f"Camera index must be >= 0, got {source}.")
        return source, True

    raw = str(source).strip()
    if not raw:
        raise ValueError("Camera source cannot be empty.")

    if raw.isdigit():
        return int(raw), True

    parsed = urlparse(raw)
    if parsed.scheme.lower() in _LIVE_SCHEMES:
        return raw, True

    file_path = Path(raw)
    if not file_path.is_file():
        raise FileNotFoundError(f"Video source file not found: {file_path}")
    return str(file_path), False


def _resize_frame(frame: np.ndarray, target_width: int) -> np.ndarray:
    """Resize frame proportionally to `target_width` when positive."""
    if target_width <= 0 or frame.size == 0:
        return frame
    height, width = frame.shape[:2]
    if width == 0 or width == target_width:
        return frame
    scale = target_width / float(width)
    target_height = max(1, int(round(height * scale)))
    interpolation = (
        cv2.INTER_AREA if target_width < width else cv2.INTER_LINEAR
    )
    return cv2.resize(
        frame, (target_width, target_height), interpolation=interpolation
    )


class FrameSource:
    """Resilient video frame reader for webcams, IP streams, and files."""

    def __init__(
        self,
        source: int | str | Path | None = None,
        *,
        frame_width: int | None = None,
        initial_backoff: float = 0.5,
        max_backoff: float = 30.0,
        max_retries: int = 5,
        loop_file: bool = False,
        capture_factory: Callable[[int | str], Any] = cv2.VideoCapture,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize the frame source and open the underlying video capture.

        Args:
            source: Webcam index, RTSP/HTTP URL, or video file path. Defaults
                to `settings.camera_source`.
            frame_width: Target output width in pixels (`0` keeps native size).
                Defaults to `settings.frame_width`.
            initial_backoff: Initial reconnect delay in seconds.
            max_backoff: Maximum reconnect delay in seconds.
            max_retries: Maximum reconnect attempts per failed `read()` call.
            loop_file: When True, loops local video files instead of ending.
            capture_factory: Callable returning a VideoCapture-like object.
            sleep_fn: Sleep function used during backoff waits.
        """
        if initial_backoff <= 0:
            raise ValueError("initial_backoff must be > 0.")
        if max_backoff < initial_backoff:
            raise ValueError("max_backoff must be >= initial_backoff.")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")

        resolved_source = settings.camera_source if source is None else source
        self.source, self.is_live = _parse_source(resolved_source)
        self.frame_width = (
            settings.frame_width if frame_width is None else frame_width
        )
        if self.frame_width < 0:
            raise ValueError("frame_width must be >= 0.")

        self._initial_backoff = initial_backoff
        self._max_backoff = max_backoff
        self._max_retries = max_retries
        self._loop_file = loop_file
        self._capture_factory = capture_factory
        self._sleep_fn = sleep_fn

        self._backoff = initial_backoff
        self._closed = False
        self._cap: Any = None
        self._open_capture()

    def _open_capture(self) -> bool:
        """Open a fresh capture handle and return whether it succeeded."""
        self._release_capture()
        cap = self._capture_factory(self.source)
        if cap is not None and cap.isOpened():
            self._cap = cap
            return True
        if cap is not None:
            cap.release()
        return False

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def _read_raw(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None or not self._cap.isOpened():
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            return False, None
        return True, frame

    def _reconnect_and_read(self) -> tuple[bool, np.ndarray]:
        """Retry opening a dropped live stream using exponential backoff."""
        for attempt in range(1, self._max_retries + 1):
            if self._closed:
                break
            delay = self._backoff
            logger.warning(
                "Stream unavailable for source=%r; reconnecting in %.2fs "
                "(attempt %d/%d).",
                self.source,
                delay,
                attempt,
                self._max_retries,
            )
            self._sleep_fn(delay)
            self._backoff = min(self._backoff * 2.0, self._max_backoff)

            if self._closed:
                break

            if self._open_capture():
                ok, frame = self._read_raw()
                if ok and frame is not None:
                    logger.info(
                        "Reconnected to video source=%r on attempt %d.",
                        self.source,
                        attempt,
                    )
                    self._backoff = self._initial_backoff
                    return True, _resize_frame(frame, self.frame_width)
                logger.warning(
                    "Capture opened for source=%r but frame read failed.",
                    self.source,
                )

        logger.error(
            "Failed to read from video source=%r after %d reconnect "
            "attempt(s).",
            self.source,
            self._max_retries,
        )
        return False, _empty_frame()

    def read(self) -> tuple[bool, np.ndarray]:
        """Read and resize the next frame, reconnecting live streams on drop.

        Returns:
            Tuple `(ok, frame)` where `ok` is True when a valid frame was read
            and `frame` is a BGR `np.ndarray` (empty when `ok` is False).
        """
        if self._closed:
            return False, _empty_frame()

        ok, frame = self._read_raw()
        if ok and frame is not None:
            self._backoff = self._initial_backoff
            return True, _resize_frame(frame, self.frame_width)

        if not self.is_live:
            cap_open = self._cap is not None and self._cap.isOpened()
            if self._loop_file and cap_open:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._read_raw()
                if ok and frame is not None:
                    return True, _resize_frame(frame, self.frame_width)
            logger.info("Reached end of video source=%r.", self.source)
            return False, _empty_frame()

        return self._reconnect_and_read()

    def release(self) -> None:
        """Release the underlying video capture resources cleanly."""
        if not self._closed:
            logger.debug("Releasing video source=%r.", self.source)
        self._closed = True
        self._release_capture()

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


def run_demo(source: int | str | Path | None = None) -> None:
    """Display live video from configured source and quit on 'q'."""
    setup_logging(settings)
    window_name = "FaceWatch - Live Video (press 'q' to quit)"
    reader = FrameSource(source)
    logger.info("Starting live video demo with source=%r.", reader.source)
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                if not reader.is_live:
                    logger.info("Video playback finished.")
                    break
                continue
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                logger.info("Demo stopped by user.")
                break
    finally:
        reader.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_demo()
