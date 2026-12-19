"""Unit tests for FaceWatch configuration and logging setup."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import ConfigError, Settings, load_settings, setup_logging


def _write_env(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_settings_from_env_file(tmp_path: Path) -> None:
    env_file = _write_env(
        tmp_path / ".env",
        [
            "CAMERA_SOURCE=rtsp://user:pass@192.168.1.10/stream",
            "TELEGRAM_TOKEN=123456:ABC-DEF",
            "TELEGRAM_CHAT_ID=987654321",
            "MATCH_THRESHOLD=0.42",
            "ALERT_COOLDOWN_SEC=90",
            "PROCESS_EVERY_N_FRAMES=3",
            "QUIET_MODE=true",
            "UNKNOWN_REPEAT_LIMIT=5",
            "DB_PATH=custom.db",
            "LOG_LEVEL=debug",
        ],
    )

    loaded = load_settings(env_file, strict=True, include_os_env=False)

    assert isinstance(loaded, Settings)
    assert loaded.camera_source == "rtsp://user:pass@192.168.1.10/stream"
    assert loaded.parsed_camera_source == (
        "rtsp://user:pass@192.168.1.10/stream"
    )
    assert loaded.telegram_token == "123456:ABC-DEF"
    assert loaded.telegram_chat_id == "987654321"
    assert loaded.match_threshold == pytest.approx(0.42)
    assert loaded.alert_cooldown_sec == 90
    assert loaded.process_every_n_frames == 3
    assert loaded.quiet_mode is True
    assert loaded.unknown_repeat_limit == 5
    assert loaded.db_path == "custom.db"
    assert loaded.log_level == "DEBUG"


def test_parsed_camera_source_webcam_index(tmp_path: Path) -> None:
    env_file = _write_env(tmp_path / ".env", ["CAMERA_SOURCE=0"])
    loaded = load_settings(env_file, strict=False, include_os_env=False)
    assert loaded.parsed_camera_source == 0


def test_load_settings_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Configuration file not found"):
        load_settings(tmp_path / "missing.env")


def test_load_settings_strict_missing_required_keys(tmp_path: Path) -> None:
    env_file = _write_env(
        tmp_path / ".env",
        [
            "CAMERA_SOURCE=0",
            "DB_PATH=facewatch.db",
        ],
    )

    with pytest.raises(ConfigError, match="TELEGRAM_TOKEN"):
        load_settings(env_file, strict=True, include_os_env=False)


def test_validate_required_reports_missing_keys() -> None:
    cfg = Settings(camera_source="0", telegram_token="", telegram_chat_id="")
    with pytest.raises(ConfigError, match="TELEGRAM_TOKEN, TELEGRAM_CHAT_ID"):
        cfg.validate_required()


@pytest.mark.parametrize(
    ("line", "expected_error"),
    [
        ("CAMERA_SOURCE=", "CAMERA_SOURCE cannot be empty"),
        ("MATCH_THRESHOLD=1.5", "MATCH_THRESHOLD must be <= 1.0"),
        ("MATCH_THRESHOLD=abc", "Invalid float for MATCH_THRESHOLD"),
        ("ALERT_COOLDOWN_SEC=-1", "ALERT_COOLDOWN_SEC must be >= 0"),
        ("PROCESS_EVERY_N_FRAMES=0", "PROCESS_EVERY_N_FRAMES must be >= 1"),
        ("QUIET_MODE=maybe", "Invalid boolean for QUIET_MODE"),
        ("UNKNOWN_REPEAT_LIMIT=0", "UNKNOWN_REPEAT_LIMIT must be >= 1"),
        ("LOG_LEVEL=VERBOSE", "Invalid LOG_LEVEL"),
    ],
)
def test_load_settings_invalid_values(
    tmp_path: Path, line: str, expected_error: str
) -> None:
    env_file = _write_env(tmp_path / ".env", [line])
    with pytest.raises(ConfigError, match=expected_error):
        load_settings(env_file, strict=False, include_os_env=False)


def test_load_settings_from_os_environ(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CAMERA_SOURCE", "1")
    monkeypatch.setenv("TELEGRAM_TOKEN", "tok")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "chat")
    monkeypatch.setenv("DB_PATH", "env.db")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")

    loaded = load_settings(strict=True)
    assert loaded.parsed_camera_source == 1
    assert loaded.log_level == "WARNING"


def test_setup_logging_creates_rotating_file_and_avoids_duplicates(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "logs" / "facewatch.log"
    cfg = Settings(log_level="DEBUG", log_file=str(log_path))

    logger = setup_logging(cfg, logger_name="facewatch.test")
    logger = setup_logging(cfg, logger_name="facewatch.test")
    logger.info("stage1 logging check")

    assert len(logger.handlers) == 2
    assert log_path.is_file()
    assert "stage1 logging check" in log_path.read_text(encoding="utf-8")

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
