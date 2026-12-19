"""Telegram photo alerts with cooldown, quiet mode, and offline queue."""

from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable
import uuid

import cv2
import numpy as np
import requests

from config import settings

logger = logging.getLogger("facewatch.alerts")

TELEGRAM_API_BASE = "https://api.telegram.org"
DEFAULT_QUEUE_DIR = Path("alert_queue")

_STATE_LOCK = threading.Lock()
_last_alert_ts: dict[tuple[str, str], float] = {}


def _redact_token(text: str, token: str) -> str:
    """Remove any occurrence of the Telegram bot token from log strings."""
    if not token:
        return text
    return text.replace(token, "[REDACTED]")


def _normalize_kind(name: str, kind: str) -> str:
    clean_kind = kind.strip().lower()
    if "spoof" in clean_kind:
        return "spoof"
    if clean_kind == "unknown" or name.strip().lower() == "unknown":
        return "unknown"
    return "known"


def format_caption(name: str, kind: str, ts: datetime) -> str:
    """Build alert caption containing name, timestamp, and status label."""
    kind_norm = _normalize_kind(name, kind)
    clean_name = name.strip() or "Unknown"
    ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")

    if kind_norm == "spoof":
        status_label = "Possible spoof"
    elif kind_norm == "unknown":
        status_label = "Unknown"
    else:
        status_label = "Known"

    return (
        f"FaceWatch Alert\n"
        f"Name: {clean_name}\n"
        f"Status: {status_label}\n"
        f"Time: {ts_str}"
    )


def _encode_jpeg(image: np.ndarray) -> bytes:
    """Validate BGR ndarray and encode it as JPEG bytes."""
    if (
        image is None
        or not isinstance(image, np.ndarray)
        or image.size == 0
        or image.ndim < 2
    ):
        raise ValueError("image must be a non-empty numpy ndarray.")
    ok, buffer = cv2.imencode(".jpg", image)
    if not ok:
        raise ValueError("Failed to encode alert image to JPEG.")
    return buffer.tobytes()


def _should_suppress_quiet_mode(
    name: str, kind_norm: str, quiet_mode: bool
) -> bool:
    if not quiet_mode:
        return False
    # In quiet mode, alert only for unknown people (and spoof attempts).
    return kind_norm == "known" and name.strip().lower() != "unknown"


def _is_in_cooldown(
    key: tuple[str, str], ts_epoch: float, cooldown_sec: int
) -> bool:
    if cooldown_sec <= 0:
        return False
    last_epoch = _last_alert_ts.get(key)
    if last_epoch is None:
        return False
    elapsed = ts_epoch - last_epoch
    return 0.0 <= elapsed < float(cooldown_sec)


def _post_photo_with_retry(
    *,
    token: str,
    chat_id: str,
    photo_bytes: bytes,
    caption: str,
    post_fn: Callable[..., Any],
    sleep_fn: Callable[[float], None],
    max_retries: int,
    initial_backoff: float,
    max_backoff: float,
    timeout: float,
) -> tuple[bool, bool]:
    """Send photo to Telegram with backoff.

    Returns:
        `(sent_ok, retryable_failure)` where `retryable_failure` is True when
        the failure looks transient/offline and should be queued.
    """
    url = f"{TELEGRAM_API_BASE}/bot{token}/sendPhoto"
    delay = initial_backoff

    for attempt in range(max_retries + 1):
        try:
            response = post_fn(
                url,
                data={"chat_id": chat_id, "caption": caption},
                files={"photo": ("alert.jpg", photo_bytes, "image/jpeg")},
                timeout=timeout,
            )
            status_code = getattr(response, "status_code", 0)
            if 200 <= status_code < 300:
                try:
                    payload = response.json()
                    if (
                        isinstance(payload, dict)
                        and payload.get("ok") is False
                    ):
                        desc = _redact_token(
                            str(payload.get("description", "API error")), token
                        )
                        logger.error("Telegram API rejected alert: %s", desc)
                        return False, False
                except ValueError:
                    pass
                return True, False

            retryable = status_code == 429 or status_code >= 500
            logger.warning(
                "Telegram sendPhoto failed with HTTP %d (attempt %d/%d).",
                status_code,
                attempt + 1,
                max_retries + 1,
            )
            if not retryable:
                return False, False
        except requests.RequestException as exc:
            safe_msg = _redact_token(str(exc), token)
            logger.warning(
                "Telegram sendPhoto request error (attempt %d/%d): %s",
                attempt + 1,
                max_retries + 1,
                safe_msg,
            )

        if attempt < max_retries:
            sleep_fn(delay)
            delay = min(delay * 2.0, max_backoff)

    return False, True


def _enqueue_alert(
    queue_dir: Path,
    *,
    photo_bytes: bytes,
    caption: str,
    name: str,
    kind: str,
    ts: datetime,
) -> Path:
    """Persist a failed alert to disk for later delivery."""
    queue_dir.mkdir(parents=True, exist_ok=True)
    stamp = ts.strftime("%Y%m%d_%H%M%S_%f")
    item_id = f"{stamp}_{uuid.uuid4().hex[:8]}"
    img_path = queue_dir / f"{item_id}.jpg"
    meta_path = queue_dir / f"{item_id}.json"

    img_path.write_bytes(photo_bytes)
    meta = {
        "name": name,
        "kind": kind,
        "ts": ts.isoformat(),
        "caption": caption,
        "image_file": img_path.name,
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    logger.warning(
        "Queued offline alert for %r (%s) at %s.", name, kind, meta_path.name
    )
    return meta_path


def flush_queue(
    *,
    queue_dir: str | Path = DEFAULT_QUEUE_DIR,
    post_fn: Callable[..., Any] = requests.post,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_retries: int = 1,
    initial_backoff: float = 0.5,
    max_backoff: float = 4.0,
    timeout: float = 10.0,
) -> int:
    """Attempt to deliver queued offline alerts in chronological order.

    Returns the number of queued alerts successfully delivered.
    """
    qdir = Path(queue_dir)
    if not qdir.is_dir():
        return 0

    token = settings.telegram_token.strip()
    chat_id = settings.telegram_chat_id.strip()
    if not token or not chat_id:
        return 0

    meta_files = sorted(qdir.glob("*.json"))
    if not meta_files:
        return 0

    sent_count = 0
    for meta_path in meta_files:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            img_path = qdir / meta["image_file"]
            photo_bytes = img_path.read_bytes()
            caption = str(meta["caption"])
        except Exception as exc:
            logger.error(
                "Corrupt queued alert %s (%s); removing.", meta_path.name, exc
            )
            meta_path.unlink(missing_ok=True)
            continue

        sent_ok, retryable = _post_photo_with_retry(
            token=token,
            chat_id=chat_id,
            photo_bytes=photo_bytes,
            caption=caption,
            post_fn=post_fn,
            sleep_fn=sleep_fn,
            max_retries=max_retries,
            initial_backoff=initial_backoff,
            max_backoff=max_backoff,
            timeout=timeout,
        )
        if sent_ok:
            sent_count += 1
            img_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            logger.info("Delivered queued offline alert: %s", meta_path.name)
        elif retryable:
            # Stop flushing on first connectivity failure to keep FIFO order.
            break
        else:
            # Permanent 4xx rejection: drop invalid item so queue won't jam.
            img_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)

    return sent_count


def get_queue_size(queue_dir: str | Path = DEFAULT_QUEUE_DIR) -> int:
    """Return the number of alerts currently stored in the offline queue."""
    qdir = Path(queue_dir)
    if not qdir.is_dir():
        return 0
    return len(list(qdir.glob("*.json")))


def reset_cooldowns() -> None:
    """Clear tracked per-person cooldown timestamps (intended for tests)."""
    with _STATE_LOCK:
        _last_alert_ts.clear()


def send_alert(
    name: str,
    image: np.ndarray,
    kind: str,
    ts: datetime,
    *,
    queue_dir: str | Path = DEFAULT_QUEUE_DIR,
    post_fn: Callable[..., Any] = requests.post,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_retries: int = 2,
    initial_backoff: float = 0.5,
    max_backoff: float = 4.0,
    timeout: float = 10.0,
) -> bool:
    """Send a Telegram photo alert with cooldown, quiet mode, and queue.

    Args:
        name: Person name or `"Unknown"`.
        image: BGR image frame or face snapshot (`np.ndarray`).
        kind: Alert category such as `"known"`, `"unknown"`, or `"spoof"`.
        ts: Event timestamp (`datetime`).

    Returns:
        True if the alert was sent immediately via Telegram, False if it was
        suppressed (quiet mode / cooldown), misconfigured, or queued offline.
    """
    photo_bytes = _encode_jpeg(image)
    kind_norm = _normalize_kind(name, kind)

    if _should_suppress_quiet_mode(name, kind_norm, settings.quiet_mode):
        logger.debug(
            "Alert suppressed for %r (%s) by QUIET_MODE.", name, kind_norm
        )
        return False

    cooldown_key = (name.strip().lower() or "unknown", kind_norm)
    ts_epoch = ts.timestamp()
    with _STATE_LOCK:
        if _is_in_cooldown(
            cooldown_key, ts_epoch, settings.alert_cooldown_sec
        ):
            logger.debug(
                "Alert suppressed for %r (%s) due to %ds cooldown.",
                name,
                kind_norm,
                settings.alert_cooldown_sec,
            )
            return False

    token = settings.telegram_token.strip()
    chat_id = settings.telegram_chat_id.strip()
    if not token or not chat_id:
        logger.error(
            "Telegram alert skipped: missing token or chat ID."
        )
        return False

    caption = format_caption(name, kind, ts)

    sent_ok, retryable = _post_photo_with_retry(
        token=token,
        chat_id=chat_id,
        photo_bytes=photo_bytes,
        caption=caption,
        post_fn=post_fn,
        sleep_fn=sleep_fn,
        max_retries=max_retries,
        initial_backoff=initial_backoff,
        max_backoff=max_backoff,
        timeout=timeout,
    )

    if sent_ok:
        with _STATE_LOCK:
            _last_alert_ts[cooldown_key] = ts_epoch
        logger.info("Sent Telegram alert for %r (%s).", name, kind_norm)
        flush_queue(
            queue_dir=queue_dir,
            post_fn=post_fn,
            sleep_fn=sleep_fn,
            max_retries=1,
            initial_backoff=initial_backoff,
            max_backoff=max_backoff,
            timeout=timeout,
        )
        return True

    if retryable:
        with _STATE_LOCK:
            _last_alert_ts[cooldown_key] = ts_epoch
        _enqueue_alert(
            Path(queue_dir),
            photo_bytes=photo_bytes,
            caption=caption,
            name=name,
            kind=kind_norm,
            ts=ts,
        )
    return False
