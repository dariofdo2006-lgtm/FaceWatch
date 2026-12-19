"""Unit and integration tests for FaceWatch person and face detection."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import detector


class _FakeTensorList:
    def __init__(self, rows: list[list[float]]) -> None:
        self._rows = rows

    def tolist(self) -> list[list[float]] | list[float]:
        return self._rows


class _FakeYoloBoxes:
    def __init__(
        self, xyxy: list[list[float]], conf: list[float]
    ) -> None:
        self.xyxy = _FakeTensorList(xyxy)
        self.conf = SimpleNamespace(tolist=lambda: conf)

    def __len__(self) -> int:
        return len(self.xyxy._rows)


class _FakeYoloModel:
    def __init__(self, results: list[Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._results = results

    def predict(
        self,
        frame: np.ndarray,
        *,
        classes: list[int],
        conf: float,
        verbose: bool,
    ) -> list[Any]:
        self.calls.append(
            {"shape": frame.shape, "classes": classes, "conf": conf}
        )
        return self._results


class _FakeFaceDetector:
    def __init__(self, detections: list[Any]) -> None:
        self.calls = 0
        self.closed = False
        self._detections = detections

    def process(self, rgb_frame: np.ndarray) -> Any:
        self.calls += 1
        return SimpleNamespace(detections=self._detections)

    def close(self) -> None:
        self.closed = True


def _make_mp_detection(
    xmin: float, ymin: float, width: float, height: float, score: float
) -> Any:
    rel_box = SimpleNamespace(
        xmin=xmin, ymin=ymin, width=width, height=height
    )
    return SimpleNamespace(
        location_data=SimpleNamespace(relative_bounding_box=rel_box),
        score=[score],
    )


@pytest.fixture(autouse=True)
def _reset_detector_singletons() -> None:
    detector.reset_models()
    yield
    detector.reset_models()


def test_empty_frames_produce_no_detection_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Model loader must not run on empty frames")

    monkeypatch.setattr(detector, "_get_person_model", fail_if_called)
    monkeypatch.setattr(detector, "_get_face_detector", fail_if_called)

    empty = np.empty((0, 0, 3), dtype=np.uint8)
    assert detector.detect_people(empty) == []
    assert detector.detect_faces(empty) == []

    frame_detector = detector.FrameDetector(every_n=2)
    assert frame_detector.process(empty) == ([], [])
    assert frame_detector.process(None) == ([], [])


def test_detect_people_uses_person_class_clamps_and_caches_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_boxes = _FakeYoloBoxes(
        xyxy=[[-10.0, 20.0, 400.0, 260.0], [50.0, 50.0, 50.0, 80.0]],
        conf=[0.91, 0.75],
    )
    fake_model = _FakeYoloModel([SimpleNamespace(boxes=fake_boxes)])
    load_count = 0

    class _FakeYOLO:
        def __init__(self, weights: str) -> None:
            nonlocal load_count
            load_count += 1
            self.weights = weights

        def predict(self, *args: Any, **kwargs: Any) -> list[Any]:
            return fake_model.predict(*args, **kwargs)

    import ultralytics

    monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLO)

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    boxes1 = detector.detect_people(frame, confidence=0.6)
    boxes2 = detector.detect_people(frame, confidence=0.6)

    assert load_count == 1
    assert boxes1 == [(0, 20, 320, 240, pytest.approx(0.91))]
    assert boxes2 == boxes1
    assert fake_model.calls[0]["classes"] == [0]
    assert fake_model.calls[0]["conf"] == pytest.approx(0.6)


def test_detect_faces_converts_relative_boxes_and_caches_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mp_det = _make_mp_detection(0.25, 0.25, 0.5, 0.5, 0.96)
    fake_mp = _FakeFaceDetector([mp_det])
    init_count = 0

    def fake_face_detection_cls(**kwargs: Any) -> _FakeFaceDetector:
        nonlocal init_count
        init_count += 1
        return fake_mp

    import mediapipe as mp

    monkeypatch.setattr(
        mp.solutions.face_detection, "FaceDetection", fake_face_detection_cls
    )

    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    faces1 = detector.detect_faces(frame, confidence=0.55)
    faces2 = detector.detect_faces(frame, confidence=0.55)

    assert init_count == 1
    assert fake_mp.calls == 2
    assert faces1 == [(100, 50, 300, 150, pytest.approx(0.96))]
    assert faces2 == faces1


def test_frame_detector_processes_every_nth_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    person_calls = 0
    face_calls = 0

    def fake_people(frame: np.ndarray, *, confidence: float) -> list[Any]:
        nonlocal person_calls
        person_calls += 1
        return [(10, 10, 100, 200, 0.9)]

    def fake_faces(frame: np.ndarray, *, confidence: float) -> list[Any]:
        nonlocal face_calls
        face_calls += 1
        return [(30, 20, 70, 60, 0.95)]

    monkeypatch.setattr(detector, "detect_people", fake_people)
    monkeypatch.setattr(detector, "detect_faces", fake_faces)

    runner = detector.FrameDetector(every_n=3, confidence=0.5)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    p0, f0 = runner.process(frame)  # frame 0 -> runs
    p1, f1 = runner.process(frame)  # frame 1 -> cached
    p2, f2 = runner.process(frame)  # frame 2 -> cached
    p3, f3 = runner.process(frame)  # frame 3 -> runs

    assert person_calls == 2
    assert face_calls == 2
    assert p0 == p1 == p2 == p3 == [(10, 10, 100, 200, 0.9)]
    assert f0 == f1 == f2 == f3 == [(30, 20, 70, 60, 0.95)]


def test_draw_detections_and_invalid_confidence() -> None:
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    annotated = detector.draw_detections(
        frame,
        people=[(10, 10, 80, 110, 0.88)],
        faces=[(25, 20, 55, 50, 0.93)],
        fps=18.5,
    )

    assert annotated.shape == frame.shape
    assert np.any(annotated != frame)
    assert np.all(frame == 0)

    with pytest.raises(ValueError, match="Detection confidence"):
        detector.detect_people(frame, confidence=1.5)

    with pytest.raises(ValueError, match="every_n"):
        detector.FrameDetector(every_n=0)


def test_real_mediapipe_face_detection_on_sample_image() -> None:
    sample = np.full((240, 320, 3), 128, dtype=np.uint8)
    faces = detector.detect_faces(sample, confidence=0.5)
    assert isinstance(faces, list)
    assert faces == []
