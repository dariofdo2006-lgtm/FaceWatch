"""Unit and UI smoke tests for the FaceWatch Streamlit dashboard."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

import app
from config import Settings
import db
import enroll


def _encode_jpg_bytes(width: int = 120, height: int = 120) -> bytes:
    img = np.full((height, width, 3), 160, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_app_reads_database_only_through_db_module() -> None:
    source = Path(app.__file__).read_text(encoding="utf-8")
    assert "import sqlite3" not in source


def test_verify_password() -> None:
    assert app.verify_password("secret123", "secret123") is True
    assert app.verify_password("wrong", "secret123") is False
    assert app.verify_password("", "") is True


def test_compute_dashboard_metrics_and_snapshot_lookup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file = tmp_path / "dash.db"
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir()
    snap_img = snap_dir / "visit1.jpg"
    snap_img.write_bytes(_encode_jpg_bytes())

    day = datetime(2026, 12, 12, 10, 0, 0)
    db.log_visit("Alice", day, snap_img, True, db_path=db_file)
    db.log_visit("Alice", day, snap_img, True, db_path=db_file)
    db.log_visit("Unknown", day, snap_img, False, db_path=db_file)
    db.mark_attendance("Alice", day, db_path=db_file)

    metrics = app.compute_dashboard_metrics(day.date(), db_path=db_file)
    assert metrics == {
        "visitors_today": 3,
        "known_faces": 2,
        "unknown_alerts": 1,
        "present_count": 1,
    }

    assert (
        app.get_latest_snapshot_path(snap_dir, db_path=db_file) == snap_img
    )
    latest_img = snap_dir / "latest.jpg"
    latest_img.write_bytes(_encode_jpg_bytes())
    assert (
        app.get_latest_snapshot_path(snap_dir, db_path=db_file) == latest_img
    )


def test_enroll_uploaded_photos_stores_embeddings_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    enc_path = tmp_path / "encodings.pkl"

    monkeypatch.setattr(
        app.detector,
        "detect_faces",
        lambda img: [] if img.shape[1] == 121 else [(10, 10, 90, 90, 0.99)],
    )
    monkeypatch.setattr(
        app.recognizer,
        "embed",
        lambda crop: np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(enroll, "get_backend_name", lambda: "insightface")

    added, warnings = app.enroll_uploaded_photos(
        "Alice",
        [
            ("good.jpg", _encode_jpg_bytes(120, 120)),
            ("noface.jpg", _encode_jpg_bytes(121, 120)),
            ("corrupt.jpg", b"not-an-image"),
        ],
        encodings_path=enc_path,
    )

    assert added == 1
    assert len(warnings) == 2
    assert enroll.list_enrolled(enc_path) == ["Alice"]
    assert [p.name for p in tmp_path.iterdir()] == ["encodings.pkl"]


def test_readonly_settings_rows_never_expose_secret_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "999999:DO_NOT_SHOW_IN_UI"
    monkeypatch.setattr(
        app,
        "settings",
        Settings(
            camera_source="rtsp://cam.local/stream",
            telegram_token=secret,
            telegram_chat_id="12345",
            match_threshold=0.42,
        ),
    )

    rows = app.get_readonly_settings_rows()
    by_key = {row["Setting"]: row["Value"] for row in rows}
    assert by_key["CAMERA_SOURCE"] == "rtsp://cam.local/stream"
    assert by_key["MATCH_THRESHOLD"] == "0.42"
    assert by_key["TELEGRAM_CONFIGURED"] == "True"
    assert secret not in str(rows)


def test_streamlit_apptest_login_and_dashboard_render(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlit.testing.v1 import AppTest

    import config

    db_file = tmp_path / "ui.db"
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    db.init_db(db_file).close()

    cfg = Settings(
        db_path=str(db_file),
        snapshots_dir=str(snap_dir),
        dashboard_password="pw123",
    )
    monkeypatch.setattr(config, "settings", cfg)
    monkeypatch.setattr(db, "settings", cfg)
    monkeypatch.setattr(app, "settings", cfg)
    monkeypatch.setattr(config, "setup_logging", lambda *a, **kw: None)

    at = AppTest.from_file(str(Path(app.__file__)))
    at.run(timeout=15)
    assert not at.exception
    assert any("Login" in title.value for title in at.title)

    # Wrong password keeps user on login gate.
    at.text_input[0].input("wrong").run(timeout=15)
    at.button[0].click().run(timeout=15)
    assert any("Invalid password" in err.value for err in at.error)

    # Correct password opens dashboard and KPI cards.
    at.text_input[0].input("pw123").run(timeout=15)
    at.button[0].click().run(timeout=15)
    assert not at.exception
    assert any("FaceWatch Security" in t.value for t in at.title)
    assert len(at.metric) == 4

    # Navigate to Setup page (first-run camera test).
    at.sidebar.radio[0].set_value("Setup").run(timeout=15)
    assert not at.exception
    assert any("First-Run Setup" in s.value for s in at.subheader)

    # Navigate to Settings page.
    at.sidebar.radio[0].set_value("Settings").run(timeout=15)
    assert not at.exception
    assert any("Settings" in s.value for s in at.subheader)


def test_camera_connection_check_on_video_and_failure(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "cam.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (160, 120),
    )
    assert writer.isOpened()
    writer.write(np.full((120, 160, 3), 100, dtype=np.uint8))
    writer.release()

    ok, msg, frame = app.test_camera_connection(str(video_path))
    assert ok is True
    assert "Connected" in msg
    assert frame is not None and frame.shape[1] > 0

    ok_fail, err_msg, no_frame = app.test_camera_connection(
        str(tmp_path / "missing.avi")
    )
    assert ok_fail is False
    assert "Connection failed" in err_msg
    assert no_frame is None


def test_is_first_run_detection(tmp_path: Path) -> None:
    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    enc = tmp_path / "encodings.pkl"

    assert app.is_first_run(snapshots_dir=snaps, encodings_path=enc) is True
    (snaps / "latest.jpg").write_bytes(_encode_jpg_bytes())
    assert app.is_first_run(snapshots_dir=snaps, encodings_path=enc) is False
