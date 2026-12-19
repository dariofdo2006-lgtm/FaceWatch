"""Person (YOLOv8n) and face (MediaPipe) detection for FaceWatch."""

from __future__ import annotations

import logging
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from config import settings, setup_logging
from frame_source import FrameSource

logger = logging.getLogger("facewatch.detector")

DetectionBox = tuple[int, int, int, int, float]

_PERSON_CLASS_ID = 0
_MODEL_LOCK = threading.Lock()
_person_model: Any = None
_face_detector: Any = None
_face_detector_key: tuple[int, float] | None = None


def _is_empty_frame(frame: np.ndarray | None) -> bool:
    """Return True when frame is missing, empty, or lacks spatial dims."""
    if frame is None or not isinstance(frame, np.ndarray):
        return True
    if frame.size == 0 or frame.ndim < 2:
        return True
    return frame.shape[0] <= 0 or frame.shape[1] <= 0


def _resolve_confidence(confidence: float | None) -> float:
    value = settings.detection_confidence if confidence is None else confidence
    if not (0.0 < value <= 1.0):
        raise ValueError(
            f"Detection confidence must be in (0.0, 1.0], got {value}."
        )
    return float(value)


def _clamp_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    width: int,
    height: int,
    score: float,
) -> DetectionBox | None:
    """Clamp coordinates to image bounds and drop degenerate boxes."""
    cx1 = max(0, min(width, int(round(x1))))
    cy1 = max(0, min(height, int(round(y1))))
    cx2 = max(0, min(width, int(round(x2))))
    cy2 = max(0, min(height, int(round(y2))))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return (cx1, cy1, cx2, cy2, float(score))


def _get_person_model(weights_path: str = "yolov8n.pt") -> Any:
    """Load and cache the singleton YOLOv8n model."""
    global _person_model
    with _MODEL_LOCK:
        if _person_model is None:
            from ultralytics import YOLO

            logger.info("Loading YOLOv8 person detector (%s).", weights_path)
            _person_model = YOLO(weights_path)
        return _person_model


def _get_face_detector(
    min_confidence: float,
    *,
    model_selection: int = 0,
) -> Any:
    """Load and cache the singleton MediaPipe face detector."""
    global _face_detector, _face_detector_key
    key = (model_selection, min_confidence)
    with _MODEL_LOCK:
        if _face_detector is None or _face_detector_key != key:
            import mediapipe as mp

            if _face_detector is not None and hasattr(_face_detector, "close"):
                _face_detector.close()
            logger.info(
                "Loading MediaPipe face detector "
                "(model_selection=%d, min_confidence=%.2f).",
                model_selection,
                min_confidence,
            )
            _face_detector = mp.solutions.face_detection.FaceDetection(
                model_selection=model_selection,
                min_detection_confidence=min_confidence,
            )
            _face_detector_key = key
        return _face_detector


def reset_models() -> None:
    """Release cached detector singletons (intended for tests/shutdown)."""
    global _person_model, _face_detector, _face_detector_key
    with _MODEL_LOCK:
        _person_model = None
        if _face_detector is not None and hasattr(_face_detector, "close"):
            _face_detector.close()
        _face_detector = None
        _face_detector_key = None


def detect_people(
    frame: np.ndarray,
    *,
    confidence: float | None = None,
) -> list[DetectionBox]:
    """Detect people in a BGR frame using YOLOv8n (COCO person class only).

    Args:
        frame: Input BGR image array.
        confidence: Optional confidence threshold override in (0.0, 1.0].

    Returns:
        List of `(x1, y1, x2, y2, score)` tuples in pixel coordinates.
    """
    if _is_empty_frame(frame):
        return []

    conf = _resolve_confidence(confidence)
    height, width = frame.shape[:2]
    model = _get_person_model()
    results = model.predict(
        frame,
        classes=[_PERSON_CLASS_ID],
        conf=conf,
        verbose=False,
    )

    detections: list[DetectionBox] = []
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        xyxy_list = boxes.xyxy.tolist()
        conf_list = boxes.conf.tolist()
        for coords, score in zip(xyxy_list, conf_list):
            box = _clamp_box(
                coords[0],
                coords[1],
                coords[2],
                coords[3],
                width,
                height,
                float(score),
            )
            if box is not None:
                detections.append(box)
    return detections


def detect_faces(
    frame: np.ndarray,
    *,
    confidence: float | None = None,
    model_selection: int = 0,
) -> list[DetectionBox]:
    """Detect faces in a BGR frame using MediaPipe FaceDetection.

    Args:
        frame: Input BGR image array.
        confidence: Optional confidence threshold override in (0.0, 1.0].
        model_selection: MediaPipe model selection (0=short range, 1=full).

    Returns:
        List of `(x1, y1, x2, y2, score)` tuples in pixel coordinates.
    """
    if _is_empty_frame(frame):
        return []

    conf = _resolve_confidence(confidence)
    height, width = frame.shape[:2]
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    detector = _get_face_detector(conf, model_selection=model_selection)
    results = detector.process(rgb_frame)

    raw_detections = getattr(results, "detections", None) or []
    faces: list[DetectionBox] = []
    for det in raw_detections:
        rel_box = det.location_data.relative_bounding_box
        x1 = rel_box.xmin * width
        y1 = rel_box.ymin * height
        x2 = (rel_box.xmin + rel_box.width) * width
        y2 = (rel_box.ymin + rel_box.height) * height
        score = float(det.score[0]) if det.score else 0.0
        box = _clamp_box(x1, y1, x2, y2, width, height, score)
        if box is not None:
            faces.append(box)
    return faces


class FrameDetector:
    """Runs person and face detection every N-th non-empty frame."""

    def __init__(
        self,
        *,
        every_n: int | None = None,
        confidence: float | None = None,
    ) -> None:
        step = settings.process_every_n_frames if every_n is None else every_n
        if step < 1:
            raise ValueError(f"every_n must be >= 1, got {step}.")
        self.every_n = step
        self.confidence = _resolve_confidence(confidence)
        self._frame_count = 0
        self._last_people: list[DetectionBox] = []
        self._last_faces: list[DetectionBox] = []

    def process(
        self, frame: np.ndarray | None
    ) -> tuple[list[DetectionBox], list[DetectionBox]]:
        """Return `(people_boxes, face_boxes)` with N-th frame throttling."""
        if _is_empty_frame(frame):
            return [], []

        assert frame is not None
        should_run = (self._frame_count % self.every_n) == 0
        self._frame_count += 1

        if should_run:
            self._last_people = detect_people(
                frame, confidence=self.confidence
            )
            self._last_faces = detect_faces(
                frame, confidence=self.confidence
            )

        return list(self._last_people), list(self._last_faces)


def draw_detections(
    frame: np.ndarray,
    people: list[DetectionBox],
    faces: list[DetectionBox],
    fps: float | None = None,
) -> np.ndarray:
    """Draw person boxes, face boxes, and optional FPS overlay on a copy."""
    canvas = frame.copy()
    for x1, y1, x2, y2, score in people:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(
            canvas,
            f"person {score:.2f}",
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 200, 0),
            1,
            cv2.LINE_AA,
        )

    for x1, y1, x2, y2, score in faces:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 180, 0), 2)
        cv2.putText(
            canvas,
            f"face {score:.2f}",
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 180, 0),
            1,
            cv2.LINE_AA,
        )

    if fps is not None:
        cv2.putText(
            canvas,
            f"FPS: {fps:.1f}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def run_demo(source: int | str | Path | None = None) -> None:
    """Run live person/face detection demo with bounding boxes and FPS."""
    setup_logging(settings)
    window_name = "FaceWatch - Detector Demo (press 'q' to quit)"
    reader = FrameSource(source)
    frame_detector = FrameDetector()
    logger.info("Starting detector demo with source=%r.", reader.source)

    prev_time = time.perf_counter()
    fps = 0.0
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                if not reader.is_live:
                    logger.info("Video playback finished.")
                    break
                continue

            people, faces = frame_detector.process(frame)
            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = (
                    inst_fps
                    if fps == 0.0
                    else (0.85 * fps + 0.15 * inst_fps)
                )

            annotated = draw_detections(frame, people, faces, fps=fps)
            cv2.imshow(window_name, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                logger.info("Detector demo stopped by user.")
                break
    finally:
        reader.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_demo()
