"""Unit tests for Telegram alerts, cooldowns, quiet mode, and offline queue."""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import requests

import alerts
from config import Settings

SECRET_TOKEN = "999999:SUPER_SECRET_BOT_TOKEN_XYZ"
CHAT_ID = "123456789"


class _FakeResponse:
    def __init__(self, status_code: int = 200, payload: Any = None) -> None:
        self.status_code = status_code
        self._payload = {"ok": True} if payload is None else payload

    def json(self) -> Any:
        return self._payload


@pytest.fixture(autouse=True)
def _reset_alerts_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    alerts.reset_cooldowns()
    monkeypatch.setattr(
        alerts,
        "settings",
        Settings(
            telegram_token=SECRET_TOKEN,
            telegram_chat_id=CHAT_ID,
            alert_cooldown_sec=60,
            quiet_mode=False,
        ),
    )
    yield
    alerts.reset_cooldowns()


def _sample_image() -> np.ndarray:
    return np.full((80, 80, 3), 120, dtype=np.uint8)


def test_send_alert_formats_known_unknown_and_spoof_captions(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        calls.append({"url": url, **kwargs})
        return _FakeResponse(200)

    ts = datetime(2026, 12, 12, 9, 30, 15)
    qdir = tmp_path / "queue"

    assert (
        alerts.send_alert(
            "Alice",
            _sample_image(),
            "known",
            ts,
            queue_dir=qdir,
            post_fn=fake_post,
        )
        is True
    )
    assert (
        alerts.send_alert(
            "Unknown",
            _sample_image(),
            "unknown",
            ts + timedelta(seconds=1),
            queue_dir=qdir,
            post_fn=fake_post,
        )
        is True
    )
    assert (
        alerts.send_alert(
            "Bob",
            _sample_image(),
            "spoof",
            ts + timedelta(seconds=2),
            queue_dir=qdir,
            post_fn=fake_post,
        )
        is True
    )

    assert len(calls) == 3
    assert calls[0]["url"].endswith("/sendPhoto")
    assert calls[0]["data"]["chat_id"] == CHAT_ID
    assert "Alice" in calls[0]["data"]["caption"]
    assert "Known" in calls[0]["data"]["caption"]
    assert "2026-12-12 09:30:15" in calls[0]["data"]["caption"]

    assert "Unknown" in calls[1]["data"]["caption"]
    assert "Bob" in calls[2]["data"]["caption"]
    assert "Possible spoof" in calls[2]["data"]["caption"]
    assert "photo" in calls[0]["files"]


def test_send_alert_per_person_cooldown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        alerts,
        "settings",
        Settings(
            telegram_token=SECRET_TOKEN,
            telegram_chat_id=CHAT_ID,
            alert_cooldown_sec=60,
        ),
    )
    sent_captions: list[str] = []

    def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        sent_captions.append(kwargs["data"]["caption"])
        return _FakeResponse(200)

    qdir = tmp_path / "queue"
    t0 = datetime(2026, 12, 12, 10, 0, 0)

    assert (
        alerts.send_alert(
            "Alice",
            _sample_image(),
            "known",
            t0,
            queue_dir=qdir,
            post_fn=fake_post,
        )
        is True
    )
    # Within 60s cooldown -> suppressed.
    assert (
        alerts.send_alert(
            "Alice",
            _sample_image(),
            "known",
            t0 + timedelta(seconds=30),
            queue_dir=qdir,
            post_fn=fake_post,
        )
        is False
    )
    # Different person -> allowed immediately.
    assert (
        alerts.send_alert(
            "Bob",
            _sample_image(),
            "known",
            t0 + timedelta(seconds=31),
            queue_dir=qdir,
            post_fn=fake_post,
        )
        is True
    )
    # After 60s cooldown -> Alice allowed again.
    assert (
        alerts.send_alert(
            "Alice",
            _sample_image(),
            "known",
            t0 + timedelta(seconds=61),
            queue_dir=qdir,
            post_fn=fake_post,
        )
        is True
    )
    assert len(sent_captions) == 3


def test_quiet_mode_alerts_only_unknown_and_spoof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        alerts,
        "settings",
        Settings(
            telegram_token=SECRET_TOKEN,
            telegram_chat_id=CHAT_ID,
            quiet_mode=True,
            alert_cooldown_sec=0,
        ),
    )
    calls = 0

    def fake_post(url: str, **kwargs: Any) -> _FakeResponse:
        nonlocal calls
        calls += 1
        return _FakeResponse(200)

    qdir = tmp_path / "queue"
    ts = datetime(2026, 12, 12, 11, 0, 0)

    assert (
        alerts.send_alert(
            "Alice",
            _sample_image(),
            "known",
            ts,
            queue_dir=qdir,
            post_fn=fake_post,
        )
        is False
    )
    assert calls == 0

    assert (
        alerts.send_alert(
            "Unknown",
            _sample_image(),
            "unknown",
            ts,
            queue_dir=qdir,
            post_fn=fake_post,
        )
        is True
    )
    assert (
        alerts.send_alert(
            "Alice",
            _sample_image(),
            "spoof",
            ts,
            queue_dir=qdir,
            post_fn=fake_post,
        )
        is True
    )
    assert calls == 2


def test_send_alert_retries_with_backoff_and_never_logs_token(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky_post(url: str, **kwargs: Any) -> _FakeResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise requests.ConnectionError(
                "Failed to connect to "
                f"https://api.telegram.org/bot{SECRET_TOKEN}/sendPhoto"
            )
        if attempts == 2:
            return _FakeResponse(503)
        return _FakeResponse(200)

    qdir = tmp_path / "queue"
    ts = datetime(2026, 12, 12, 12, 0, 0)

    with caplog.at_level(logging.DEBUG, logger="facewatch.alerts"):
        ok = alerts.send_alert(
            "Alice",
            _sample_image(),
            "known",
            ts,
            queue_dir=qdir,
            post_fn=flaky_post,
            sleep_fn=sleeps.append,
            max_retries=2,
            initial_backoff=0.5,
            max_backoff=4.0,
        )

    assert ok is True
    assert attempts == 3
    assert sleeps == [0.5, 1.0]
    assert alerts.get_queue_size(qdir) == 0
    assert SECRET_TOKEN not in caplog.text
    assert "[REDACTED]" in caplog.text


def test_offline_queue_stores_and_flushes_when_internet_returns(
    tmp_path: Path,
) -> None:
    qdir = tmp_path / "queue"
    sleeps: list[float] = []
    online = False
    delivered: list[str] = []

    def network_post(url: str, **kwargs: Any) -> _FakeResponse:
        if not online:
            raise requests.ConnectionError("Network unreachable")
        delivered.append(kwargs["data"]["caption"])
        return _FakeResponse(200)

    t0 = datetime(2026, 12, 12, 13, 0, 0)
    # Outage: alert fails retries and gets queued.
    sent1 = alerts.send_alert(
        "Unknown",
        _sample_image(),
        "unknown",
        t0,
        queue_dir=qdir,
        post_fn=network_post,
        sleep_fn=sleeps.append,
        max_retries=1,
        initial_backoff=0.25,
    )
    assert sent1 is False
    assert alerts.get_queue_size(qdir) == 1
    assert delivered == []

    # Internet returns: next alert succeeds and flushes queued alert.
    online = True
    sent2 = alerts.send_alert(
        "Alice",
        _sample_image(),
        "known",
        t0 + timedelta(seconds=10),
        queue_dir=qdir,
        post_fn=network_post,
        sleep_fn=sleeps.append,
        max_retries=1,
    )
    assert sent2 is True
    assert alerts.get_queue_size(qdir) == 0
    assert len(delivered) == 2
    assert "Alice" in delivered[0]
    assert "Unknown" in delivered[1]


def test_send_alert_missing_credentials_and_invalid_image(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        alerts.send_alert(
            "Alice",
            np.empty((0, 0, 3), dtype=np.uint8),
            "known",
            datetime.now(),
        )

    monkeypatch.setattr(
        alerts,
        "settings",
        Settings(telegram_token="", telegram_chat_id=""),
    )
    with caplog.at_level(logging.ERROR, logger="facewatch.alerts"):
        ok = alerts.send_alert(
            "Alice",
            _sample_image(),
            "known",
            datetime(2026, 12, 12, 14, 0, 0),
            queue_dir=tmp_path / "queue",
        )
    assert ok is False
    assert "missing token or chat ID" in caplog.text
