"""Integration and fault-tolerance tests for pipeline.py and main.py."""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import pickle
from typing import Any

import cv2
import numpy as np
import pytest

import alerts
from config import Settings
import db
import liveness
import main
import pipeline
import recognizer


class _FakeResponse:
    def __init__(self, status_code: int = 200) -> None:
        self.status_code = status_code

    def json(self) -> dict[str, Any]:
        return {"ok": True}


def _create_test_video(path: Path, frames: list[np.ndarray]) -> Path:
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened()
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


def _write_encodings(path: Path, name: str, vec: np.ndarray) -> Path:
    payload = {
        "version": 1,
        "backend": "insightface",
        "people": {
            name: {
                "embedding": vec,
                "embeddings": [vec],
                "count": 1,
            }
        },
    }
    with path.open("wb") as handle:
        pickle.dump(payload, handle)
    return path


@pytest.fixture(autouse=True)
def _reset_state() -> None:
    alerts.reset_cooldowns()
    pipeline.reset_smoother()
    recognizer.reset_encodings_cache()
    liveness.reset_models()
    yield
    alerts.reset_cooldowns()
    pipeline.reset_smoother()
    recognizer.reset_encodings_cache()
    liveness.reset_models()


def test_end_to_end_sample_video_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_file = tmp_path / "facewatch.db"
    snap_dir = tmp_path / "snapshots"
    queue_dir = tmp_path / "queue"
    enc_path = _write_encodings(
        tmp_path / "encodings.pkl",
        "Alice",
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )

    cfg = Settings(
        camera_source="0",
        telegram_token="123456:TEST_TOKEN",
        telegram_chat_id="99999",
        match_threshold=0.45,
        alert_cooldown_sec=300,
        process_every_n_frames=1,
        quiet_mode=False,
        unknown_repeat_limit=2,
        db_path=str(db_file),
        snapshots_dir=str(snap_dir),
        frame_width=320,
        liveness_enabled=True,
    )
    for mod in (alerts, db, liveness, main, pipeline, recognizer):
        monkeypatch.setattr(mod, "settings", cfg, raising=False)

    # Prepare 4 video frames with distinct brightness levels:
    # frames 0 & 1 -> Alice, frame 2 -> Unknown, and frame 3 -> spoof.
    def make_tagged_frame(tag: int) -> np.ndarray:
        frame = np.full((240, 320, 3), tag, dtype=np.uint8)
        return frame

    video_path = _create_test_video(
        tmp_path / "sample.avi",
        [
            make_tagged_frame(30),
            make_tagged_frame(30),
            make_tagged_frame(120),
            make_tagged_frame(210),
        ],
    )

    monkeypatch.setattr(
        pipeline.detector,
        "detect_people",
        lambda f: [(20, 10, 280, 230, 0.92)],
    )
    monkeypatch.setattr(
        pipeline.detector,
        "detect_faces",
        lambda f: (
            [(20, 40, 120, 180, 0.95)]
            if int(f.mean()) < 80
            else [(190, 40, 290, 180, 0.95)]
        ),
    )
    monkeypatch.setattr(
        pipeline.liveness,
        "is_live",
        lambda crop: int(crop.mean()) < 180,
    )
    monkeypatch.setattr(
        pipeline.recognizer,
        "embed",
        lambda crop: (
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            if int(crop.mean()) < 80
            else np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        ),
    )

    real_match = recognizer.match
    monkeypatch.setattr(
        pipeline.recognizer,
        "match",
        lambda emb: real_match(emb, encodings_path=enc_path),
    )

    sent_alerts: list[str] = []

    def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        sent_alerts.append(kwargs["data"]["caption"])
        return _FakeResponse(200)

    real_send_alert = alerts.send_alert
    monkeypatch.setattr(
        pipeline.alerts,
        "send_alert",
        lambda name, image, kind, ts: real_send_alert(
            name, image, kind, ts, queue_dir=queue_dir, post_fn=fake_post
        ),
    )

    with caplog.at_level(logging.INFO, logger="facewatch.pipeline"):
        processed = main.run_loop(source=video_path)

    assert processed == 4
    assert "Stage timing (ms)" in caplog.text

    # Attendance marked once per day for Alice.
    attendance_rows = db.get_attendance(db_path=db_file)
    assert len(attendance_rows) == 1
    assert attendance_rows[0]["name"] == "Alice"

    # Cooldown deduplicates repeat Alice visit on frame 1:
    # 3 visitor rows expected: Alice (x1), Unknown (x1), and spoof (x1).
    visitors = db.get_visitors(db_path=db_file)
    assert len(visitors) == 3
    names = {v["name"] for v in visitors}
    assert names == {"Alice", "Unknown", "Unknown (spoof)"}
    for v in visitors:
        assert Path(v["image_path"]).is_file()
    assert (snap_dir / "latest.jpg").is_file()

    # Cooldown prevents duplicate Alice alert on frame 1;
    # 3 distinct alerts expected: Alice (known), Unknown, Unknown (spoof).
    assert len(sent_alerts) == 3
    assert any("Alice" in c and "Known" in c for c in sent_alerts)
    assert any("Unknown" in c for c in sent_alerts)
    assert any("Possible spoof" in c for c in sent_alerts)


def test_unknown_repeat_limit_triggers_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_file = tmp_path / "repeat.db"
    snap_dir = tmp_path / "snaps"
    cfg = Settings(
        db_path=str(db_file),
        snapshots_dir=str(snap_dir),
        unknown_repeat_limit=2,
        telegram_token="",
        telegram_chat_id="",
    )
    for mod in (alerts, db, pipeline):
        monkeypatch.setattr(mod, "settings", cfg, raising=False)

    monkeypatch.setattr(pipeline.detector, "detect_people", lambda f: [])
    monkeypatch.setattr(
        pipeline.detector,
        "detect_faces",
        lambda f: [(20, 20, 80, 80, 0.9)],
    )
    monkeypatch.setattr(pipeline.liveness, "is_live", lambda c: True)
    monkeypatch.setattr(
        pipeline.recognizer,
        "embed",
        lambda c: np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )
    monkeypatch.setattr(
        pipeline.recognizer, "match", lambda e: ("Unknown", 0.9)
    )

    frame = np.full((120, 160, 3), 100, dtype=np.uint8)
    ts = datetime(2026, 12, 12, 15, 0, 0)

    with caplog.at_level(logging.WARNING, logger="facewatch.pipeline"):
        res1 = pipeline.process_frame(frame, ts=ts)
        res2 = pipeline.process_frame(frame, ts=ts)

    assert res1[0]["unknown_count"] == 1
    assert res1[0]["repeat_alert"] is False
    assert res2[0]["unknown_count"] == 2
    assert res2[0]["repeat_alert"] is True
    assert "Repeated unknown visitor detected" in caplog.text


def test_pipeline_isolates_module_failures_and_main_handles_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(
        db_path=str(tmp_path / "fail.db"),
        snapshots_dir=str(tmp_path / "snaps"),
        process_every_n_frames=1,
    )
    for mod in (alerts, db, main, pipeline):
        monkeypatch.setattr(mod, "settings", cfg, raising=False)

    # Even if person detection, alerts, and DB fail, process_frame survives.
    monkeypatch.setattr(
        pipeline.detector,
        "detect_people",
        lambda f: (_ for _ in ()).throw(RuntimeError("yolo boom")),
    )
    monkeypatch.setattr(
        pipeline.detector,
        "detect_faces",
        lambda f: [(10, 10, 90, 90, 0.99)],
    )
    monkeypatch.setattr(pipeline.liveness, "is_live", lambda c: True)
    monkeypatch.setattr(
        pipeline.recognizer,
        "embed",
        lambda c: np.array([1.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(
        pipeline.recognizer, "match", lambda e: ("Alice", 0.1)
    )
    monkeypatch.setattr(
        pipeline.alerts,
        "send_alert",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("alert boom")),
    )
    monkeypatch.setattr(
        pipeline.db,
        "mark_attendance",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("db boom")),
    )
    monkeypatch.setattr(
        pipeline.db,
        "log_visit",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("log boom")),
    )

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    out = pipeline.process_frame(frame)
    assert len(out) == 1
    assert out[0]["name"] == "Alice"
    assert out[0]["alert_sent"] is False
    assert out[0]["attendance_marked"] is False
    assert out[0]["visit_id"] is None

    # Graceful shutdown on KeyboardInterrupt in main.run_loop.
    released = False

    class _InterruptReader:
        is_live = True
        source = "0"

        def __init__(self, source: Any = None) -> None:
            self._calls = 0

        def read(self) -> tuple[bool, np.ndarray]:
            self._calls += 1
            if self._calls == 1:
                return True, frame
            raise KeyboardInterrupt

        def release(self) -> None:
            nonlocal released
            released = True

    monkeypatch.setattr(main, "FrameSource", _InterruptReader)
    monkeypatch.setattr(
        main.pipeline,
        "process_frame",
        lambda f: (_ for _ in ()).throw(RuntimeError("frame boom")),
    )

    processed = main.run_loop(source="0")
    assert processed == 0
    assert released is True
