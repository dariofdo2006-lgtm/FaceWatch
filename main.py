"""Main runtime loop for FaceWatch."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import signal
import threading
from typing import Any, Sequence

import cv2

from config import settings, setup_logging
import db
from frame_source import FrameSource
import pipeline

logger = logging.getLogger("facewatch.main")


def _draw_overlay(frame: Any, results: list[dict[str, Any]]) -> Any:
    canvas = frame.copy()
    for item in results:
        x1, y1, x2, y2 = item["box"]
        name = item["name"]
        color = (0, 220, 0) if item["is_known"] else (0, 165, 255)
        if item["kind"] == "spoof":
            color = (0, 0, 255)
            label = "Possible spoof"
        elif item["match_score"] is not None:
            label = f"{name} ({item['match_score']:.2f})"
        else:
            label = name
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            label,
            (x1, max(18, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def run_loop(
    source: int | str | Path | None = None,
    *,
    show: bool = False,
    max_frames: int | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """Run the FaceWatch camera capture and processing loop.

    Returns:
        Number of frames processed through `pipeline.process_frame()`.
    """
    db.init_db()
    shutdown_flag = threading.Event() if stop_event is None else stop_event

    def _handle_signal(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; shutting down gracefully.", signum)
        shutdown_flag.set()

    prev_sigint = None
    prev_sigterm = None
    if threading.current_thread() is threading.main_thread():
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _handle_signal)
        if hasattr(signal, "SIGTERM"):
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _handle_signal)

    reader = FrameSource(source)
    frame_idx = 0
    processed_count = 0
    last_results: list[dict[str, Any]] = []
    window_name = "FaceWatch (press 'q' to quit)"

    logger.info(
        "FaceWatch started (source=%r, every_n=%d).",
        reader.source,
        settings.process_every_n_frames,
    )

    try:
        while not shutdown_flag.is_set():
            if max_frames is not None and frame_idx >= max_frames:
                break

            ok, frame = reader.read()
            if not ok:
                if not reader.is_live:
                    logger.info("Reached end of video stream.")
                    break
                continue

            if (frame_idx % settings.process_every_n_frames) == 0:
                try:
                    last_results = pipeline.process_frame(frame)
                    processed_count += 1
                except Exception as exc:
                    logger.error(
                        "Unexpected error in process_frame (frame=%d): %s",
                        frame_idx,
                        exc,
                    )

            frame_idx += 1

            if show:
                canvas = _draw_overlay(frame, last_results)
                cv2.imshow(window_name, canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Quit requested via display window.")
                    break
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt received; stopping FaceWatch.")
    finally:
        reader.release()
        if show:
            cv2.destroyAllWindows()
        if threading.current_thread() is threading.main_thread():
            if prev_sigint is not None:
                signal.signal(signal.SIGINT, prev_sigint)
            if prev_sigterm is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_sigterm)
        logger.info(
            "FaceWatch stopped cleanly after %d read / %d processed frame(s).",
            frame_idx,
            processed_count,
        )
    return processed_count


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run FaceWatch main loop.")
    parser.add_argument(
        "--source",
        default=None,
        help="Optional camera/video source override.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display annotated live video window.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after reading at most N frames.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running FaceWatch."""
    setup_logging(settings)
    args = _build_parser().parse_args(argv)
    run_loop(source=args.source, show=args.show, max_frames=args.max_frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
