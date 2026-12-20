"""End-to-end frame processing pipeline tying FaceWatch modules together."""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import re
import time
from typing import Any

import cv2
import numpy as np

import alerts
from config import settings
import db
import detector
import liveness
import recognizer

logger = logging.getLogger("facewatch.pipeline")

_default_smoother = recognizer.TemporalSmoother(window_size=5)
_last_visit_ts: dict[str, float] = {}


def reset_smoother() -> None:
    """Reset temporal smoother and visit cooldowns (intended for tests)."""
    _default_smoother.reset()
    _last_visit_ts.clear()


def _should_log_visit(key: str, ts: datetime, cooldown_sec: int) -> bool:
    """Return True if `key` has not been logged within `cooldown_sec`."""
    if cooldown_sec <= 0:
        return True
    ts_epoch = ts.timestamp()
    last_epoch = _last_visit_ts.get(key)
    if last_epoch is not None and 0.0 <= (ts_epoch - last_epoch) < float(
        cooldown_sec
    ):
        return False
    _last_visit_ts[key] = ts_epoch
    return True


def _sanitize_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
    return cleaned.strip("_") or "unknown"


def _save_snapshot(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    label: str,
    ts: datetime,
    face_idx: int,
    snapshots_dir: str | Path | None = None,
) -> Path:
    """Annotate a copy of `frame` with `box`/`label` and save to snapshots/."""
    target_dir = Path(
        settings.snapshots_dir if snapshots_dir is None else snapshots_dir
    )
    target_dir.mkdir(parents=True, exist_ok=True)

    annotated = frame.copy()
    x1, y1, x2, y2 = box
    color = (0, 0, 255) if "spoof" in label.lower() else (0, 220, 0)
    if label == "Unknown":
        color = (0, 165, 255)
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        annotated,
        label,
        (x1, max(18, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )

    stamp = ts.strftime("%Y%m%d_%H%M%S_%f")
    safe_label = _sanitize_filename(label)
    filename = f"{stamp}_{face_idx}_{safe_label}.jpg"
    out_path = target_dir / filename
    cv2.imwrite(str(out_path), annotated)
    cv2.imwrite(str(target_dir / "latest.jpg"), annotated)
    return out_path


def _safe_crop(
    frame: np.ndarray, box: tuple[int, int, int, int]
) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    cx1 = max(0, min(width, x1))
    cy1 = max(0, min(height, y1))
    cx2 = max(0, min(width, x2))
    cy2 = max(0, min(height, y2))
    return frame[cy1:cy2, cx1:cx2]


def process_frame(
    frame: np.ndarray,
    *,
    ts: datetime | None = None,
    snapshots_dir: str | Path | None = None,
    smoother: recognizer.TemporalSmoother | None = None,
    unknown_days: int = 7,
) -> list[dict[str, Any]]:
    """Run detection, liveness, recognition, alerts, and DB logging on a frame.

    Args:
        frame: Input BGR image (`np.ndarray`).
        ts: Optional event timestamp (defaults to `datetime.now()`).
        snapshots_dir: Optional snapshot output directory override.
        smoother: Optional `TemporalSmoother` instance override.
        unknown_days: Lookback window in days for repeated unknown sightings.

    Returns:
        List of result dictionaries, one per detected face.
    """
    if (
        frame is None
        or not isinstance(frame, np.ndarray)
        or frame.size == 0
        or frame.ndim < 2
    ):
        return []

    t_start = time.perf_counter()
    event_ts = datetime.now() if ts is None else ts
    active_smoother = _default_smoother if smoother is None else smoother

    # 1. Person detection
    t0 = time.perf_counter()
    people_boxes: list[tuple[int, int, int, int, float]] = []
    try:
        people_boxes = detector.detect_people(frame)
    except Exception as exc:
        logger.error("Person detection failed: %s", exc)
    person_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Face detection
    t0 = time.perf_counter()
    face_boxes: list[tuple[int, int, int, int, float]] = []
    try:
        face_boxes = detector.detect_faces(frame)
    except Exception as exc:
        logger.error("Face detection failed: %s", exc)
    face_ms = (time.perf_counter() - t0) * 1000.0

    if not face_boxes:
        total_ms = (time.perf_counter() - t_start) * 1000.0
        logger.debug(
            "Stage timing (ms) | people=%.1f faces=%.1f total=%.1f "
            "(detected people=%d, faces=0)",
            person_ms,
            face_ms,
            total_ms,
            len(people_boxes),
        )
        return []

    # 3. Liveness + embedding/matching per face
    t_live_start = time.perf_counter()
    live_flags: list[bool | None] = []
    face_crops: list[np.ndarray] = []
    for box in face_boxes:
        crop = _safe_crop(frame, box[:4])
        face_crops.append(crop)
        if crop.size == 0:
            live_flags.append(None)
            continue
        try:
            live_flags.append(bool(liveness.is_live(crop)))
        except Exception as exc:
            logger.error("Liveness check failed: %s", exc)
            live_flags.append(None)
    liveness_ms = (time.perf_counter() - t_live_start) * 1000.0

    t_rec_start = time.perf_counter()
    embeddings: dict[int, np.ndarray] = {}
    raw_matches: dict[int, tuple[str, float]] = {}
    smooth_inputs: list[tuple[tuple[int, int, int, int], str]] = []
    smooth_indices: list[int] = []

    for idx, (box, crop, live) in enumerate(
        zip(face_boxes, face_crops, live_flags)
    ):
        if live is not True:
            continue
        try:
            emb = recognizer.embed(crop)
            name, score = recognizer.match(emb)
            embeddings[idx] = emb
            raw_matches[idx] = (name, float(score))
            smooth_inputs.append((box[:4], name))
            smooth_indices.append(idx)
        except Exception as exc:
            logger.error("Face recognition failed for face #%d: %s", idx, exc)

    smoothed_names: dict[int, str] = {}
    if smooth_inputs:
        try:
            smoothed = active_smoother.smooth_boxes(smooth_inputs)
            for idx, (_, _, stable_name) in zip(smooth_indices, smoothed):
                smoothed_names[idx] = stable_name
        except Exception as exc:
            logger.error("Temporal smoothing failed: %s", exc)
            for idx in smooth_indices:
                smoothed_names[idx] = raw_matches[idx][0]
    rec_ms = (time.perf_counter() - t_rec_start) * 1000.0

    # 4. Alerts, snapshots, and DB persistence
    t_io_start = time.perf_counter()
    results: list[dict[str, Any]] = []
    for idx, (box, live) in enumerate(zip(face_boxes, live_flags)):
        box4 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        det_score = float(box[4])

        if live is None:
            continue

        if live is False:
            should_log = _should_log_visit(
                "spoof", event_ts, settings.alert_cooldown_sec
            )
            snap_path: Path | None = None
            if should_log:
                snap_path = _save_snapshot(
                    frame,
                    box4,
                    "Possible spoof",
                    event_ts,
                    idx,
                    snapshots_dir=snapshots_dir,
                )
            alert_sent = False
            try:
                alert_sent = alerts.send_alert(
                    "Unknown", frame, "spoof", event_ts
                )
            except Exception as exc:
                logger.error("Spoof alert failed: %s", exc)

            visit_id: int | None = None
            if should_log and snap_path is not None:
                try:
                    visit_id = db.log_visit(
                        "Unknown (spoof)", event_ts, snap_path, False
                    )
                except Exception as exc:
                    logger.error("DB log_visit failed for spoof: %s", exc)

            results.append(
                {
                    "box": box4,
                    "det_score": det_score,
                    "is_live": False,
                    "name": "Unknown",
                    "match_score": None,
                    "is_known": False,
                    "kind": "spoof",
                    "attendance_marked": False,
                    "alert_sent": alert_sent,
                    "visit_id": visit_id,
                    "unknown_count": 0,
                    "repeat_alert": False,
                    "snapshot_path": (
                        str(snap_path) if snap_path is not None else ""
                    ),
                    "people_count": len(people_boxes),
                }
            )
            continue

        if idx not in raw_matches:
            continue

        _, match_score = raw_matches[idx]
        final_name = smoothed_names.get(idx, raw_matches[idx][0])
        is_known = final_name != "Unknown"
        kind = "known" if is_known else "unknown"

        emb_key: str | None = None
        if is_known:
            visit_key = f"known:{final_name.lower()}"
        else:
            try:
                emb_key = db.make_embedding_key(embeddings[idx])
                visit_key = f"unknown:{emb_key}"
            except Exception:
                visit_key = "unknown"

        should_log = _should_log_visit(
            visit_key, event_ts, settings.alert_cooldown_sec
        )
        snap_path = None
        if should_log:
            snap_path = _save_snapshot(
                frame,
                box4,
                final_name,
                event_ts,
                idx,
                snapshots_dir=snapshots_dir,
            )

        alert_sent = False
        try:
            alert_sent = alerts.send_alert(
                final_name, frame, kind, event_ts
            )
        except Exception as exc:
            logger.error("Alert failed for %r: %s", final_name, exc)

        attendance_marked = False
        visit_id = None
        unknown_count = 0
        repeat_alert = False

        if is_known:
            try:
                attendance_marked = db.mark_attendance(final_name, event_ts)
            except Exception as exc:
                logger.error(
                    "DB mark_attendance failed for %r: %s", final_name, exc
                )
            if should_log and snap_path is not None:
                try:
                    visit_id = db.log_visit(
                        final_name, event_ts, snap_path, True
                    )
                except Exception as exc:
                    logger.error(
                        "DB log_visit failed for %r: %s", final_name, exc
                    )
        else:
            if should_log and snap_path is not None:
                try:
                    visit_id = db.log_visit(
                        "Unknown", event_ts, snap_path, False
                    )
                except Exception as exc:
                    logger.error("DB log_visit failed for Unknown: %s", exc)

            try:
                if emb_key is None:
                    emb_key = db.make_embedding_key(embeddings[idx])
                db.record_unknown_face(emb_key, event_ts)
                unknown_count = db.unknown_seen_count(
                    emb_key, unknown_days, reference_ts=event_ts
                )
                if unknown_count >= settings.unknown_repeat_limit:
                    repeat_alert = True
                    logger.warning(
                        "Repeated unknown visitor detected: key=%s "
                        "(seen %d times in %d days, limit=%d).",
                        emb_key,
                        unknown_count,
                        unknown_days,
                        settings.unknown_repeat_limit,
                    )
            except Exception as exc:
                logger.error("Unknown repeat tracking failed: %s", exc)

        results.append(
            {
                "box": box4,
                "det_score": det_score,
                "is_live": True,
                "name": final_name,
                "match_score": match_score,
                "is_known": is_known,
                "kind": kind,
                "attendance_marked": attendance_marked,
                "alert_sent": alert_sent,
                "visit_id": visit_id,
                "unknown_count": unknown_count,
                "repeat_alert": repeat_alert,
                "snapshot_path": (
                    str(snap_path) if snap_path is not None else ""
                ),
                "people_count": len(people_boxes),
            }
        )

    io_ms = (time.perf_counter() - t_io_start) * 1000.0
    total_ms = (time.perf_counter() - t_start) * 1000.0
    logger.info(
        "Stage timing (ms) | people=%.1f faces=%.1f liveness=%.1f "
        "recognition=%.1f io=%.1f total=%.1f | faces=%d",
        person_ms,
        face_ms,
        liveness_ms,
        rec_ms,
        io_ms,
        total_ms,
        len(results),
    )
    return results
