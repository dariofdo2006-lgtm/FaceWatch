"""Streamlit customer dashboard for FaceWatch."""

from __future__ import annotations

from datetime import date
import hmac
import logging
from pathlib import Path
from typing import Any, Sequence

import cv2
# Load mediapipe before Streamlit/pyarrow to avoid Windows DLL conflicts.
import mediapipe  # noqa: F401
import numpy as np
import pandas as pd
import streamlit as st

import alerts
from config import settings, setup_logging
import db
import detector
import enroll
from frame_source import FrameSource
import recognizer

logger = logging.getLogger("facewatch.app")


def verify_password(entered: str, expected: str) -> bool:
    """Verify dashboard password using constant-time comparison."""
    if not expected:
        return True
    return hmac.compare_digest(
        entered.encode("utf-8"), expected.encode("utf-8")
    )


def compute_dashboard_metrics(
    target_date: date | None = None,
    *,
    db_path: str | Path | None = None,
) -> dict[str, int]:
    """Compute today's KPI card counts strictly via `db.py`."""
    day = date.today() if target_date is None else target_date
    visitors = db.get_visitors(target_date=day, limit=5000, db_path=db_path)
    attendance = db.get_attendance(
        start_date=day, end_date=day, db_path=db_path
    )
    known_count = sum(1 for row in visitors if row["is_known"])
    unknown_count = sum(1 for row in visitors if not row["is_known"])
    return {
        "visitors_today": len(visitors),
        "known_faces": known_count,
        "unknown_alerts": unknown_count,
        "present_count": len(attendance),
    }


def _decode_image_bytes(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    return img


def enroll_uploaded_photos(
    name: str,
    files: Sequence[tuple[str, bytes]],
    *,
    encodings_path: str | Path = enroll.DEFAULT_ENCODINGS_PATH,
) -> tuple[int, list[str]]:
    """Enroll a person from uploaded photo bytes, storing embeddings only.

    Returns:
        `(added_count, warnings)` where `added_count` is the number of valid
        single-face images embedded into `encodings.pkl`.
    """
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Person name cannot be empty.")
    if not files:
        raise ValueError("Please upload at least one photo.")

    vectors: list[np.ndarray] = []
    warnings: list[str] = []

    for filename, raw_bytes in files:
        img = _decode_image_bytes(raw_bytes)
        if img is None:
            warnings.append(f"{filename}: unreadable image file.")
            continue

        faces = detector.detect_faces(img)
        if len(faces) != 1:
            warnings.append(
                f"{filename}: expected exactly 1 face, found {len(faces)}."
            )
            continue

        x1, y1, x2, y2, _ = faces[0]
        height, width = img.shape[:2]
        pad_x = int(round((x2 - x1) * 0.15))
        pad_y = int(round((y2 - y1) * 0.15))
        y_start = max(0, y1 - pad_y)
        y_end = min(height, y2 + pad_y)
        x_start = max(0, x1 - pad_x)
        x_end = min(width, x2 + pad_x)
        crop = img[y_start:y_end, x_start:x_end]
        if crop.size == 0:
            warnings.append(f"{filename}: empty face crop.")
            continue

        try:
            vec = recognizer.embed(crop)
            vectors.append(vec)
        except Exception as exc:
            warnings.append(f"{filename}: embedding failed ({exc}).")

    if not vectors:
        return 0, warnings

    store = enroll.load_encodings(encodings_path)
    people: dict[str, dict[str, Any]] = dict(store.get("people", {}))
    existing = list(people.get(clean_name, {}).get("embeddings", []))
    combined = existing + vectors

    stacked = np.vstack([np.asarray(v, dtype=np.float32) for v in combined])
    centroid = stacked.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm <= 0.0:
        raise ValueError("Computed embedding centroid has zero norm.")
    centroid = (centroid / norm).astype(np.float32)

    people[clean_name] = {
        "embedding": centroid,
        "embeddings": [np.asarray(v, dtype=np.float32) for v in combined],
        "count": len(combined),
    }
    enroll.save_encodings(people, encodings_path)
    recognizer.reset_encodings_cache()
    return len(vectors), warnings


def get_latest_snapshot_path(
    snapshots_dir: str | Path | None = None,
    *,
    db_path: str | Path | None = None,
) -> Path | None:
    """Locate the latest snapshot image on disk."""
    snap_dir = Path(
        settings.snapshots_dir if snapshots_dir is None else snapshots_dir
    )
    latest = snap_dir / "latest.jpg"
    if latest.is_file():
        return latest

    recent = db.get_visitors(limit=1, db_path=db_path)
    if recent:
        candidate = Path(recent[0]["image_path"])
        if candidate.is_file():
            return candidate
    return None


def get_readonly_settings_rows() -> list[dict[str, str]]:
    """Return non-secret settings rows for the read-only Settings page."""
    return [
        {"Setting": "CAMERA_SOURCE", "Value": str(settings.camera_source)},
        {"Setting": "FRAME_WIDTH", "Value": str(settings.frame_width)},
        {
            "Setting": "DETECTION_CONFIDENCE",
            "Value": str(settings.detection_confidence),
        },
        {"Setting": "MATCH_THRESHOLD", "Value": str(settings.match_threshold)},
        {
            "Setting": "LIVENESS_ENABLED",
            "Value": str(settings.liveness_enabled),
        },
        {
            "Setting": "PROCESS_EVERY_N_FRAMES",
            "Value": str(settings.process_every_n_frames),
        },
        {
            "Setting": "ALERT_COOLDOWN_SEC",
            "Value": str(settings.alert_cooldown_sec),
        },
        {"Setting": "QUIET_MODE", "Value": str(settings.quiet_mode)},
        {
            "Setting": "UNKNOWN_REPEAT_LIMIT",
            "Value": str(settings.unknown_repeat_limit),
        },
        {"Setting": "DB_PATH", "Value": str(settings.db_path)},
        {"Setting": "SNAPSHOTS_DIR", "Value": str(settings.snapshots_dir)},
        {"Setting": "LOG_LEVEL", "Value": str(settings.log_level)},
        {
            "Setting": "TELEGRAM_CONFIGURED",
            "Value": str(
                bool(
                    settings.telegram_token.strip()
                    and settings.telegram_chat_id.strip()
                )
            ),
        },
    ]


def _render_login_gate() -> bool:
    """Render login form when `DASHBOARD_PASSWORD` is configured."""
    expected = settings.dashboard_password.strip()
    if st.session_state.get("authenticated", False):
        return True

    st.title("FaceWatch Dashboard Login")
    if not expected:
        st.warning(
            "DASHBOARD_PASSWORD is not set in .env. Set a password before "
            "deploying to a customer."
        )
        if st.button("Continue (Local Setup Mode)", type="primary"):
            st.session_state["authenticated"] = True
            st.rerun()
        return False

    with st.form("login_form"):
        entered = st.text_input("Dashboard Password", type="password")
        submitted = st.form_submit_button("Sign In")
        if submitted:
            if verify_password(entered, expected):
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Invalid password.")
    return False


def _render_kpi_cards() -> None:
    metrics = compute_dashboard_metrics()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Visitors Today", metrics["visitors_today"])
    col2.metric("Known Faces", metrics["known_faces"])
    col3.metric("Unknown Alerts", metrics["unknown_alerts"])
    col4.metric("Present Count", metrics["present_count"])


def _render_live_view() -> None:
    st.subheader("Live View")
    col_left, col_right = st.columns([2, 1])

    with col_left:
        snap = get_latest_snapshot_path()
        if snap is not None:
            st.image(str(snap), caption=f"Latest snapshot: {snap.name}")
        else:
            st.info(
                "No snapshots captured yet. Start the detector loop with "
                "`python main.py`."
            )

    with col_right:
        st.markdown("**System Status**")
        st.write(f"- Camera source: `{settings.camera_source}`")
        st.write(
            f"- Liveness check: "
            f"`{'Enabled' if settings.liveness_enabled else 'Disabled'}`"
        )
        st.write(f"- Quiet mode: `{settings.quiet_mode}`")
        st.write(f"- Offline alert queue: `{alerts.get_queue_size()}`")
        st.write(f"- Enrolled people: `{len(enroll.list_enrolled())}`")
        if st.button("Refresh"):
            st.rerun()


def _render_visitor_log() -> None:
    st.subheader("Visitor Log")
    col_filter, col_limit = st.columns([1, 1])
    with col_filter:
        filter_by_date = st.checkbox("Filter by date", value=True)
        selected_date = st.date_input("Date", value=date.today())
    with col_limit:
        limit = int(
            st.number_input(
                "Max rows", min_value=10, max_value=1000, value=100, step=10
            )
        )

    rows = db.get_visitors(
        target_date=selected_date if filter_by_date else None,
        limit=limit,
    )
    if not rows:
        st.info("No visitor records found for the selected filter.")
        return

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("**Recent Snapshots**")
    cols = st.columns(4)
    shown = 0
    for row in rows:
        img_path = Path(row["image_path"])
        if img_path.is_file():
            with cols[shown % 4]:
                st.image(
                    str(img_path),
                    caption=f"{row['name']} ({row['ts'][:19]})",
                )
            shown += 1
            if shown >= 8:
                break


def _render_attendance() -> None:
    st.subheader("Attendance")
    col_start, col_end = st.columns(2)
    with col_start:
        start_date = st.date_input("Start date", value=date.today())
    with col_end:
        end_date = st.date_input("End date", value=date.today())

    if start_date > end_date:
        st.error("Start date must be on or before end date.")
        return

    rows = db.get_attendance(start_date=start_date, end_date=end_date)
    if not rows:
        st.info("No attendance records found in this date range.")
    else:
        st.dataframe(
            pd.DataFrame(rows), use_container_width=True, hide_index=True
        )

    csv_data = db.export_attendance_csv(start_date, end_date)
    st.download_button(
        label="Download Attendance CSV",
        data=csv_data,
        file_name=f"attendance_{start_date}_{end_date}.csv",
        mime="text/csv",
    )


def _render_people() -> None:
    st.subheader("Enrolled People")
    enrolled = enroll.list_enrolled()
    if enrolled:
        st.write(f"Enrolled ({len(enrolled)}): {', '.join(enrolled)}")
    else:
        st.info("No enrolled people yet.")

    st.divider()
    col_add, col_del = st.columns(2)

    with col_add:
        st.markdown("**Add Person (Embeddings Only)**")
        with st.form("add_person_form", clear_on_submit=True):
            person_name = st.text_input("Person Name")
            uploaded = st.file_uploader(
                "Upload clear single-face photos",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            )
            consent = st.checkbox("Consent recorded for this person")
            submit_add = st.form_submit_button("Enroll Person")

        if submit_add:
            if not consent:
                st.error("Please confirm consent before enrolling.")
            elif not person_name.strip():
                st.error("Please enter a person name.")
            elif not uploaded:
                st.error("Please upload at least one photo.")
            else:
                payload = [(f.name, f.getvalue()) for f in uploaded]
                count, warns = enroll_uploaded_photos(person_name, payload)
                for msg in warns:
                    st.warning(msg)
                if count > 0:
                    st.success(
                        f"Enrolled {person_name.strip()} "
                        f"from {count} photo(s)."
                    )
                    st.rerun()
                else:
                    st.error("No valid single-face photos found.")

    with col_del:
        st.markdown("**Delete Person**")
        if enrolled:
            with st.form("delete_person_form"):
                target = st.selectbox("Select person", options=enrolled)
                submit_del = st.form_submit_button("Delete Person")
            if submit_del and target:
                if enroll.delete_person(target):
                    recognizer.reset_encodings_cache()
                    st.success(f"Deleted {target}.")
                    st.rerun()
                else:
                    st.error(f"Could not delete {target}.")
        else:
            st.caption("Enroll at least one person to enable deletion.")


def test_camera_connection(
    source: int | str | None = None,
) -> tuple[bool, str, np.ndarray | None]:
    """Attempt a single frame read from `source` to verify connectivity."""
    target = settings.camera_source if source is None else source
    reader: FrameSource | None = None
    try:
        reader = FrameSource(
            target,
            initial_backoff=0.1,
            max_backoff=0.2,
            max_retries=1,
        )
        ok, frame = reader.read()
        if ok and frame.size > 0:
            height, width = frame.shape[:2]
            return (
                True,
                f"Connected to {target!r} ({width}x{height}).",
                frame,
            )
        return False, f"Connected to {target!r}, but no frame received.", None
    except Exception as exc:
        return False, f"Connection failed for {target!r}: {exc}", None
    finally:
        if reader is not None:
            reader.release()


def is_first_run(
    snapshots_dir: str | Path | None = None,
    encodings_path: str | Path = enroll.DEFAULT_ENCODINGS_PATH,
) -> bool:
    """Return True when no people are enrolled and no snapshots exist yet."""
    has_enrolled = len(enroll.list_enrolled(encodings_path)) > 0
    has_snapshot = get_latest_snapshot_path(snapshots_dir) is not None
    return not has_enrolled and not has_snapshot


def _render_setup() -> None:
    st.subheader("First-Run Setup & Camera Test")
    st.markdown(
        "Verify your camera connection and check required configuration "
        "before starting continuous monitoring."
    )

    with st.form("camera_test_form"):
        test_source = st.text_input(
            "Camera Source (from .env or override to test)",
            value=str(settings.camera_source),
        )
        run_test = st.form_submit_button(
            "Test Camera Connection", type="primary"
        )

    if run_test:
        ok, message, frame = test_camera_connection(test_source)
        if ok and frame is not None:
            st.success(message)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            st.image(rgb, caption="Test frame captured from camera")
        else:
            st.error(message)

    st.divider()
    st.markdown("**First-Run Readiness Checklist**")
    telegram_ok = bool(
        settings.telegram_token.strip() and settings.telegram_chat_id.strip()
    )
    password_ok = bool(settings.dashboard_password.strip())
    enrolled_count = len(enroll.list_enrolled())
    checks = [
        {
            "Check": "Camera Source Configured",
            "Ready": bool(settings.camera_source.strip()),
            "Details": settings.camera_source,
        },
        {
            "Check": "Telegram Credentials Set",
            "Ready": telegram_ok,
            "Details": "Configured" if telegram_ok else "Set in .env",
        },
        {
            "Check": "Dashboard Password Set",
            "Ready": password_ok,
            "Details": (
                "Protected" if password_ok else "Set DASHBOARD_PASSWORD"
            ),
        },
        {
            "Check": "People Enrolled",
            "Ready": enrolled_count > 0,
            "Details": f"{enrolled_count} person(s) enrolled",
        },
    ]
    st.dataframe(
        pd.DataFrame(checks), use_container_width=True, hide_index=True
    )


def _render_settings() -> None:
    st.subheader("Settings (Read-Only)")
    st.caption("Edit `.env` and restart FaceWatch to change these values.")
    st.dataframe(
        pd.DataFrame(get_readonly_settings_rows()),
        use_container_width=True,
        hide_index=True,
    )


def run_app() -> None:
    """Main Streamlit UI entrypoint."""
    st.set_page_config(page_title="FaceWatch Dashboard", layout="wide")
    setup_logging(settings)
    db.init_db()

    if not _render_login_gate():
        return

    st.sidebar.title("FaceWatch")
    page_options = [
        "Live view",
        "Visitor log",
        "Attendance",
        "People",
        "Setup",
        "Settings",
    ]
    page = st.sidebar.radio(
        "Navigation",
        options=page_options,
    )
    if st.sidebar.button("Log Out"):
        st.session_state["authenticated"] = False
        st.rerun()

    st.title("FaceWatch Security & Attendance")
    if is_first_run() and page != "Setup":
        st.info(
            "First-run setup incomplete: open the **Setup** page in the "
            "sidebar to test your camera connection and verify readiness."
        )
    _render_kpi_cards()
    st.divider()

    if page == "Live view":
        _render_live_view()
    elif page == "Visitor log":
        _render_visitor_log()
    elif page == "Attendance":
        _render_attendance()
    elif page == "People":
        _render_people()
    elif page == "Setup":
        _render_setup()
    elif page == "Settings":
        _render_settings()


if __name__ == "__main__":
    run_app()
